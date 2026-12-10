import asyncio
import inspect
import json
import logging
import math
import re
from copy import copy as _shallow_copy
from dataclasses import replace as _dc_replace
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from post_graph import Edge, Vertex, WireBytesCallback, evaluate_signal_channel
from pydantic import BaseModel, Field

from post_graph_rag.chunking import make_paragraph_chunker
from post_graph_rag.communities import default_detector, group_by_community
from post_graph_rag.concepts import ConceptBuilder, concept_embed_text
from post_graph_rag.config import RAGConfig, _validate_sync_callback
from post_graph_rag.decision import (
    DecisionInput,
    DecisionVerdict,
    StakesLossMatrix,
    evaluate_decision,
    format_decision_tag,
)
from post_graph_rag.domain_trust import (
    DEFAULT_ENDORSEMENT_PREDICATES,
    VALID_DOMAIN_STAKES,
    DomainTransferGraph,
    DomainTrustReading,
    extract_domain_credit_readings,
)
from post_graph_rag.errors import EmbeddingError, ExtractionError, RAGError
from post_graph_rag.extractor import (
    ExtractionResult,
    GraphExtractor,
    date_sort_key,
    normalise_predicate,
)
from post_graph_rag.graph_store import RAGGraphStore
from post_graph_rag.llm import LLMService, RagLlmUsageCallback
from post_graph_rag.models import (
    CONCEPT_ASSOCIATION_RELATIONS,
    CONCEPT_HIERARCHY_RELATIONS,
    Concept,
    ConceptLink,
    DocumentContext,
    DocumentMetadata,
    DocumentStats,
    OntologyAuditReport,
    OntologyProposal,
    OntologySpec,
    QueryParam,
    content_hash,
    document_key,
)
from post_graph_rag.ontology import OntologyApplier, OntologyAuditor, OntologyDiscoverer
from post_graph_rag.pgm import (
    DEFAULT_DOMAIN_COUPLING_STRENGTH,
    CompiledRAGFactorGraph,
    SolveReport,
    compile_rag_factor_graph,
    format_belief_tag,
    parse_source_doc_key,
    resolve_evidence_map,
    solve_factor_graph,
    source_var_id,
)
from post_graph_rag.reporting import CommunityReporter, report_to_text
from post_graph_rag.signals import (
    InferredSignal,
    RipplePolicy,
    RippleReceipt,
    SignalSpec,
    evaluate_signal_map,
    format_signal_tag,
    modulate_score,
)
from post_graph_rag.value import (
    DEFAULT_KNN_K,
    DEFAULT_PRIOR_PRECISION,
    DEFAULT_W_CONCEPT_GRAPH,
    DEFAULT_W_KNN,
    DEFAULT_W_SOURCE,
    CalibrationStats,
    OutcomeEvent,
    OutcomeReceipt,
    ValuePrediction,
    format_value_tag,
)

logger = logging.getLogger(__name__)

RETRIEVAL_MODES = ("mix", "local", "global", "hybrid", "naive", "bypass")

ENTITY_MODES = ("mix", "local", "hybrid")
DOCUMENT_MODES = ("mix", "local", "hybrid", "naive")
GLOBAL_MODES = ("global", "hybrid")


def _accepts_resolution(detector: Callable) -> bool:
    """Whether a community detector takes a ``resolution`` argument.

    Custom detectors are free to omit it; only resolution-based algorithms such
    as Leiden use one.
    """
    try:
        return "resolution" in inspect.signature(detector).parameters
    except (TypeError, ValueError):
        return False


def _known_at(t_created: Optional[str], t_expired: Optional[str], instant: str) -> bool:
    """Was this relation part of the graph's belief state at `instant`?

    Transaction time, not validity. A relation written after the instant was not
    known yet; one whose belief was retracted before it is no longer part of
    that state. ISO-8601 UTC sorts lexically, so this compares strings rather
    than parsing — the same choice `_valid_at` makes.

    A relation with no `t_created` predates this field and is treated as always
    known, for the same reason absent validity means always valid: the absence
    records that nothing was said, not that the answer is no.
    """
    if t_created and t_created > instant:
        return False
    if t_expired and t_expired <= instant:
        return False
    return True


def _valid_at(valid_from: Optional[str], valid_to: Optional[str], as_of: str) -> bool:
    """Whether a relation holds at ``as_of``.

    Undated relations match every date. A corpus that never states periods is
    therefore unaffected by as-of filtering, which is the required behaviour:
    silence about when a fact held means it held throughout, not that it held
    nowhere.
    """
    if valid_from is None and valid_to is None:
        return True
    at = date_sort_key(as_of)
    if valid_from and date_sort_key(valid_from) > at:
        return False
    if valid_to and date_sort_key(valid_to) < at:
        return False
    return True


# Below this many tokens a clipped fragment carries no usable content, so the
# passage is dropped instead.
_MIN_CLIP_TOKENS = 32


def _share(total: Optional[int], denom: int) -> Optional[int]:
    """A channel's slice of the overall budget; None stays unlimited."""
    return None if total is None else total // denom


def _parse_instant(value):
    """An ISO instant as an aware datetime, or None when unparseable."""
    if not value:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _vertex_belief_created_at(vertex) -> Optional[datetime]:
    """Resolve a vertex's belief-time creation instant.

    Prefers an explicit ISO belief stamp in payload (``first_seen_at`` or
    ``t_created``) when present and parseable, falling back to the database
    row creation clock ``vertex.created_at``.
    """
    payload = getattr(vertex, "payload", None)
    if isinstance(payload, dict):
        for key in ("first_seen_at", "t_created"):
            raw = payload.get(key)
            if raw:
                parsed = _parse_instant(raw)
                if parsed is not None:
                    return parsed
    created = getattr(vertex, "created_at", None)
    if created is None:
        return None
    return _parse_instant(created)


def _vertex_has_explicit_belief_created_at(vertex) -> bool:
    """Whether *vertex* carries a parseable explicit belief creation stamp in payload."""
    payload = getattr(vertex, "payload", None)
    if not isinstance(payload, dict):
        return False
    for key in ("first_seen_at", "t_created"):
        raw = payload.get(key)
        if raw and _parse_instant(raw) is not None:
            return True
    return False


def _vertex_belief_updated_at(vertex) -> Optional[datetime]:
    """Resolve the latest instant at which *vertex* may have been mutated."""
    candidates: List[datetime] = []
    payload = getattr(vertex, "payload", None)
    if isinstance(payload, dict):
        for key in ("last_believed_at", "updated_at"):
            raw = payload.get(key)
            if raw:
                parsed = _parse_instant(raw)
                if parsed is not None:
                    candidates.append(parsed)
    updated = getattr(vertex, "updated_at", None)
    if updated is not None:
        parsed_upd = _parse_instant(updated)
        if parsed_upd is not None:
            candidates.append(parsed_upd)
    if not candidates:
        return None
    return max(candidates)


def _copy_vertex_with_payload(vertex: Any, new_payload: Dict[str, Any]) -> Any:
    """Return a shallow copy of *vertex* carrying *new_payload* without mutating the original."""
    if isinstance(vertex, Vertex):
        return _dc_replace(vertex, payload=new_payload)
    cloned = _shallow_copy(vertex)
    cloned.payload = new_payload
    return cloned


def _select_entity_snapshot_at(
    records: Sequence[Any],
    cutoff: datetime,
    payload: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Select the newest entity snapshot at or before *cutoff*.

    Checks append-only ``entities_data`` ``DataRecord`` rows first, then falls
    back to an optional inline ``description_history`` list inside *payload*.
    """
    eligible: List[Tuple[datetime, int, Dict[str, Any]]] = []
    for idx, rec in enumerate(records or ()):
        rec_ts = _parse_instant(getattr(rec, "timestamp", None))
        rec_payload = getattr(rec, "payload", None)
        if rec_ts is not None and rec_ts <= cutoff and isinstance(rec_payload, dict):
            raw_did = getattr(rec, "data_id", None)
            try:
                did_int = int(raw_did) if raw_did is not None else -idx
            except (TypeError, ValueError):
                did_int = -idx
            eligible.append((rec_ts, did_int, rec_payload))
    if eligible:
        eligible.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return eligible[0][2]

    if isinstance(payload, dict):
        inline = payload.get("description_history")
        if isinstance(inline, list):
            inline_eligible: List[Tuple[datetime, int, Dict[str, Any]]] = []
            for idx, entry in enumerate(inline):
                if not isinstance(entry, dict):
                    continue
                ts = _parse_instant(
                    entry.get("timestamp") or entry.get("t_created") or entry.get("at")
                )
                if ts is not None and ts <= cutoff:
                    inline_eligible.append((ts, idx, entry))
            if inline_eligible:
                inline_eligible.sort(key=lambda item: (item[0], item[1]), reverse=True)
                return inline_eligible[0][2]
    return None


def _created_at_or_before(vertex, cutoff) -> bool:
    """Whether a row existed at *cutoff*. Rows with no clock are kept.

    Keeping unstamped rows is deliberate: a missing timestamp is unknown, not
    "after", and silently dropping evidence would be the worse error.
    """
    created = _vertex_belief_created_at(vertex)
    if created is None:
        return True
    return created <= cutoff


def _truncate_by_tokens(text_items: List[str], max_tokens: Optional[int]) -> str:
    """Fit passages into a token budget, clipping the first that overflows.

    Clipping rather than dropping matters: a single passage larger than the
    budget used to break the loop before anything was selected, so one long
    document produced an *empty* context and the model answered "no
    information available" while holding none of the text it had retrieved.
    Long chunks are common -- a conversation session or a filing section
    easily exceeds a per-channel share of the default 4000-token budget -- so
    the failure was silent and total rather than graceful.
    """
    if max_tokens is None:
        return "\n".join(text_items)
    current_tokens = 0
    selected = []
    for item in text_items:
        item_tokens = max(1, len(item) // 4)
        if current_tokens + item_tokens <= max_tokens:
            selected.append(item)
            current_tokens += item_tokens
            continue
        remaining = max_tokens - current_tokens
        if remaining >= _MIN_CLIP_TOKENS:
            marker = " [truncated]"
            keep = max(0, remaining * 4 - len(marker))
            selected.append(item[:keep].rstrip() + marker)
        break
    return "\n".join(selected)


class GraphRAG:
    """Indexing and retrieval orchestrator.

    The LLM service, extractor and chunker can all be replaced, so callers can
    tune extraction or supply their own splitter without forking the library.

    ``connection`` replaces the database session too: pass an asyncpg
    ``Connection`` or ``Pool`` and this engine uses it instead of opening one
    from ``config.db_uri``, leaving ownership -- and anything the caller has
    decided about that session, a ``SET ROLE`` above all -- with the caller.
    See :class:`~post_graph_rag.graph_store.RAGGraphStore` for the two shapes
    and why a session-level role is the one that reaches retrieval.
    """

    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        llm: Optional[LLMService] = None,
        extractor: Optional[GraphExtractor] = None,
        chunker: Optional[Callable[[str], List[str]]] = None,
        community_detector: Optional[Callable[..., Dict[str, int]]] = None,
        reporter: Optional[CommunityReporter] = None,
        connection=None,
        *,
        llm_service: Optional[LLMService] = None,
        on_usage: Optional[RagLlmUsageCallback] = None,
        on_wire_bytes: Optional[WireBytesCallback] = None,
        track_wire_bytes: bool = False,
    ):
        self.config = config or RAGConfig()
        _validate_sync_callback(on_usage, "on_usage")
        _validate_sync_callback(on_wire_bytes, "on_wire_bytes")
        supplied_llm = llm or llm_service
        if supplied_llm is not None:
            self.llm = supplied_llm
            if on_usage is not None and getattr(self.llm, "on_usage", None) is None:
                self.llm.on_usage = on_usage
        else:
            self.llm = LLMService(self.config, on_usage=on_usage)
        self.extractor = extractor or GraphExtractor(
            self.llm,
            system_prompt=self.config.extraction_prompt,
            entity_types=self.config.entity_types or None,
            predicate_vocabulary=self.config.predicate_vocabulary or None,
            predicate_aliases=self.config.predicate_aliases or None,
            gleaning_passes=self.config.gleaning_passes,
            min_confidence=self.config.min_relation_confidence,
            drop_negated=self.config.drop_negated_relations,
            reject_possessive_entities=self.config.reject_possessive_entities,
            extract_validity=self.config.extract_validity,
            extraction_fn=self.config.extraction_fn,
            extraction_fn_mode=self.config.extraction_fn_mode,
            validate_external=self.config.validate_external_extraction,
            functional_predicates=self.config.functional_predicates or None,
        )
        self.chunker = chunker or make_paragraph_chunker(
            chunk_chars=self.config.chunk_chars,
            overlap_chars=self.config.chunk_overlap_chars,
        )
        self.community_detector = community_detector or default_detector
        self.reporter = reporter or CommunityReporter(
            self.llm, system_prompt=self.config.community_report_prompt
        )
        self.store = RAGGraphStore(
            self.config,
            connection=connection,
            on_wire_bytes=on_wire_bytes,
            track_wire_bytes=track_wire_bytes,
        )
        self.concept_builder = ConceptBuilder(self.store, self.llm, self.config)
        self.ontology_discoverer = OntologyDiscoverer(self.store, self.llm, self.config)
        self.ontology_applier = OntologyApplier(self.store, self.llm, self.config)
        self.ontology_auditor = OntologyAuditor(self.store, self.llm, self.config)
        self._active_ontology: Optional[OntologySpec] = None

    def set_functional_predicates(self, preds: Set[str]) -> None:
        """Replace active functional predicates on both config and extractor."""
        normed = {normalise_predicate(p) for p in (preds or set()) if p}
        self.config.functional_predicates = set(normed)
        self.extractor.functional_predicates = set(normed)

    def _sync_extractor_rules(self) -> Set[str]:
        """Propagate runtime mutations on ``config`` rules into ``extractor``."""
        cfg_funcs = {
            normalise_predicate(p)
            for p in (self.config.functional_predicates or set())
            if p
        }
        ext_funcs = set(getattr(self.extractor, "functional_predicates", set()) or set())
        merged_funcs = cfg_funcs | ext_funcs
        self.extractor.functional_predicates = merged_funcs
        if self.config.predicate_aliases:
            for k, v in self.config.predicate_aliases.items():
                if k and v:
                    self.extractor.predicate_aliases[normalise_predicate(k)] = normalise_predicate(v)
        if self.config.predicate_vocabulary:
            existing_vocab = set(self.extractor.predicate_vocabulary)
            for p in self.config.predicate_vocabulary:
                np = normalise_predicate(p)
                if np and np not in existing_vocab:
                    self.extractor.predicate_vocabulary.append(np)
                    existing_vocab.add(np)
        return merged_funcs

    async def initialize(self):
        """Initialize database connection, schema, and any persisted promoted ontology."""
        await self.store.connect()
        await self.store.initialize_schema()
        try:
            spec = await self.store.get_ontology_spec()
            if spec.version > 0:
                await self._activate_ontology_spec(spec)
        except Exception as e:
            logger.debug("Loading persisted ontology spec during initialize skipped: %s", e)

    async def _activate_ontology_spec(
        self,
        spec: OntologySpec,
        *,
        space: Optional[str] = None,
    ) -> None:
        """Merge persisted deterministic ontology rules into runtime config and extractor.

        Explicit caller RAGConfig aliases always win over promoted aliases.
        LLM extraction prompt steering (predicate_vocabulary, concept classes)
        is activated only when ``config.ontology_guide_extraction`` is True.
        """
        self._active_ontology = spec
        if spec.functional_predicates:
            merged_funcs = set(self.config.functional_predicates or set()) | {
                normalise_predicate(p) for p in spec.functional_predicates if p
            }
            self.config.functional_predicates = merged_funcs

        if spec.predicate_aliases:
            cur_aliases = dict(self.config.predicate_aliases or {})
            cur_norm_keys = {normalise_predicate(k) for k in cur_aliases}
            for alias, canonical in spec.predicate_aliases.items():
                na = normalise_predicate(alias)
                nc = normalise_predicate(canonical)
                if na and nc and na not in cur_norm_keys:
                    cur_aliases[na] = nc
                    cur_norm_keys.add(na)
            self.config.predicate_aliases = cur_aliases

        if spec.exclusive_predicate_groups:
            existing_groups = list(self.config.exclusive_predicate_groups or [])
            seen_groups = {
                tuple(sorted({normalise_predicate(p) for p in grp if p}))
                for grp in existing_groups
            }
            for grp in spec.exclusive_predicate_groups:
                norm_grp = tuple(sorted({normalise_predicate(p) for p in grp if p}))
                if len(norm_grp) >= 2 and norm_grp not in seen_groups:
                    existing_groups.append(list(norm_grp))
                    seen_groups.add(norm_grp)
            self.config.exclusive_predicate_groups = existing_groups

        if self.config.ontology_guide_extraction:
            if spec.predicate_vocabulary:
                cur_vocab = list(self.config.predicate_vocabulary or [])
                seen_v = {normalise_predicate(p) for p in cur_vocab}
                for p in spec.predicate_vocabulary:
                    np = normalise_predicate(p)
                    if np and np not in seen_v:
                        cur_vocab.append(np)
                        seen_v.add(np)
                self.config.predicate_vocabulary = cur_vocab
            try:
                concepts = await self.store.list_concepts(space=space, include_dormant=False)
                if concepts:
                    cur_types = list(getattr(self.extractor, "entity_types", None) or [])
                    seen_t = {t.lower() for t in cur_types}
                    for cv in concepts:
                        c = self.store.vertex_to_concept(cv)
                        if c.kind == "taxonomic" and c.name and c.name.lower() not in seen_t:
                            cur_types.append(c.name)
                            seen_t.add(c.name.lower())
                    if cur_types:
                        self.extractor.entity_types = cur_types
            except Exception as e:
                logger.debug("Concept class sync into extractor skipped: %s", e)

        self._sync_extractor_rules()

    async def watermark(self, space=None):
        """The database clock now, as an ISO instant.

        The starting point for a poll chain: a first caller has nothing to
        pass to changes_since, and taking the instant from the application
        server instead would reintroduce the clock skew the database-clock
        watermark exists to eliminate.
        """
        from post_graph_rag.deltas import DeltaReader
        return await DeltaReader(self.store)._db_now()

    async def changes_since(self, since, space=None,
                            include=("relations", "entities", "documents", "communities"),
                            limit=500, summary=True):
        """What changed after *since*, from belief time. See deltas.CorpusDelta.

        Defaults to summary=True -- counts only, no row transfer -- because the
        intended caller is a poller deciding whether to fetch detail at all.
        """
        from post_graph_rag.deltas import DeltaReader
        return await DeltaReader(self.store).changes_since(
            since, space=space, include=include, limit=limit, summary=summary)

    async def get_community_tree(self, space=None):
        """The community hierarchy as nested dicts, deepest level at the root.

        Single-level realms return their communities as roots with no
        children, so consumers can treat every realm as a tree.
        """
        levels = {}
        lvl = 0
        while True:
            vs = await self.store.communities_at_level(lvl, space=space)
            if not vs:
                break
            levels[lvl] = vs
            lvl += 1
        if not levels:
            return {"levels": 0, "roots": []}
        top = max(levels)
        by_id = {str(c.id): c for l in levels.values() for c in l}

        async def node(v):
            child_ids = await self.store.community_children(v.id, space=space)
            return {
                "community_id": str(v.id),
                "title": (v.payload or {}).get("title"),
                "level": int((v.payload or {}).get("level", 0)),
                "rating": (v.payload or {}).get("rating"),
                "children": [await node(by_id[str(c)]) for c in child_ids
                             if str(c) in by_id],
            }
        return {"levels": top + 1,
                "roots": [await node(v) for v in levels[top]]}

    async def children_of(self, community_id, space=None):
        return await self.store.community_children(community_id, space=space)

    async def apply_retention(self, threshold: float = 0.10, dry_run: bool = True,
                              space=None):
        """Score entities by importance and archive those below *threshold*.

        Archiving is demotion, not deletion: archived entities are withheld
        from retrieval and community builds like dormant ones, and
        restore_archived reverses it. Requires record_retrieval_events.
        dry_run=True (the default) scores and previews without writing.
        """
        from post_graph_rag.retention import RetentionManager
        return await RetentionManager(self.store).apply(
            threshold=threshold, dry_run=dry_run, space=space)

    async def restore_archived(self, entity_ids, space=None):
        """Return archived entities to active retrieval."""
        from post_graph_rag.retention import RetentionManager
        return await RetentionManager(self.store).restore(entity_ids, space=space)

    async def coverage(self, space=None):
        """Per-community retrieval coverage, least-explored first.

        Requires record_retrieval_events; without events every community
        reports zero hits, which is accurate rather than an error.
        """
        from post_graph_rag.models import CommunityCoverage
        rows = await self.store.coverage_stats(space=space)
        return [CommunityCoverage(
            community_id=r["community_id"], title=r["title"],
            members=r["members"], retrieval_hits=r["retrieval_hits"],
            last_hit_at=r["last_hit_at"],
            hit_share=(r["retrieval_hits"] / r["members"]) if r["members"] else 0.0,
        ) for r in rows]

    async def least_explored_communities(self, space=None, k: int = 5):
        """The k communities retrieval has touched least -- breadth-first
        topic selection as one call."""
        return (await self.coverage(space=space))[:k]

    async def dark_entities(self, space=None, limit: int = 100):
        """Active entities never touched by any recorded retrieval."""
        return await self.store.dark_entities(space=space, limit=limit)

    async def purge_retrieval_events(self, before: str, space=None) -> int:
        """Retention for the telemetry table; returns rows deleted.

        Delegates to post-graph delete_vertices, inheriting its refusal of an
        empty predicate -- `before` is required by signature here for the same
        reason.
        """
        return await self.store.client.delete_vertices(
            "retrieval_events", realm=self.config.realm,
            space=space or self.store.space,
            where=[("ts", "<", before)])

    async def document_stats(self, doc_key: str, space=None) -> DocumentStats:
        """What one document contributed: chunks, entities, relations, timings.

        A document that was never indexed returns zeros with ``found`` false
        rather than raising, because "indexed but empty" and "not present" are
        different answers and a caller rendering a table needs to tell them
        apart without catching an exception per row.
        """
        return await self.store.document_stats(doc_key, space=space)

    async def documents_stats(self, doc_keys=None, space=None):
        """The batch form of document_stats: two round trips for any key count.

        Use this to render a table of documents. Looping over document_stats
        would issue two queries per row; this issues two in total. When
        *doc_keys* is omitted, returns stats for all documents in *space*.
        """
        keys = None if doc_keys is None else list(doc_keys)
        return await self.store.documents_stats(keys, space=space)

    async def retract_relations(
        self,
        edge_ids: List[str],
        superseded_by_edge_id: str,
        space: Optional[str] = None,
    ) -> List[str]:
        """Explicitly close active relation edges in favour of a newer assertion."""
        target_space = space or self.config.space
        return await self.store.mark_superseded(
            [str(eid) for eid in (edge_ids or [])],
            str(superseded_by_edge_id),
            space=target_space,
        )

    async def active_relations_for_entities(
        self,
        entity_names: List[str],
        space: Optional[str] = None,
        exclude_edge_ids: Optional[Set[str]] = None,
        limit_per_entity: int = 5,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Active outgoing relations for each named entity, keyed by canonical name."""
        target_space = space or self.config.space
        out: Dict[str, List[Dict[str, Any]]] = {}
        seen_ids: Set[str] = set()
        for raw_name in entity_names or []:
            name = (raw_name or "").strip()
            if not name:
                continue
            vertex = await self.store.find_entity(name, space=target_space)
            if vertex is None or str(vertex.id) in seen_ids:
                continue
            seen_ids.add(str(vertex.id))
            canonical = (vertex.payload or {}).get("name") or name
            active = await self.store.get_active_subject_relations(
                vertex.id,
                space=target_space,
                exclude_edge_ids=exclude_edge_ids,
                limit=limit_per_entity,
            )
            if active:
                out[canonical] = active
        return out

    async def document_graph(self, doc_key: str, space=None,
                             max_entities: int = 500, max_relations: int = 1000):
        """The subgraph a document contributed, for a drill-down view.

        Output is capped and the caps are reported in ``truncated``, so a view
        never presents a partial subgraph as the whole of what a document said.
        """
        return await self.store.document_graph(
            doc_key, space=space,
            max_entities=max_entities, max_relations=max_relations)

    async def sweep_orphaned_relations(self, space=None) -> int:
        """Retire relations whose endpoint entities have all gone dormant.

        One-shot repair for graphs written before relation provenance existed.
        Those relations record no sources, so no document deletion can ever
        withdraw them and they stay live indefinitely -- still answering
        questions from documents that were removed. Nothing is deleted: the
        rows are marked dormant, exactly as document deletion would have.
        """
        return await self.store.sweep_orphaned_relations(space=space)

    async def tombstone_document(
        self,
        doc_key: str,
        *,
        space: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> Dict[str, int]:
        """Soft-tombstone a document using strictly SELECT and UPDATE (zero DELETE).

        Marks matching document chunks tombstoned (excluding them from vector
        search, mention expansion, and provenance), withdraws their chunk IDs
        from relation provenance, and refreshes entity and concept dormancy.
        """
        return await self.store.tombstone_document(doc_key, space=space, reason=reason)

    async def close(self):
        """Close database connection."""
        await self.store.close()

    # ---------------------------------------------------------------- indexing
    #
    # THE INVARIANT, stated once because it has now been re-derived three times
    # from three separate bugs:
    #
    #   A chunk's passage and its own vector are the irreducible unit.
    #   Extraction, entity embeddings, relation embeddings, supersession,
    #   mentions and community membership are all DERIVED -- recoverable by
    #   re-indexing -- and none of them may take the passage with it.
    #
    # Text that is in the corpus and retrievable by nothing is the worst
    # outcome available here: absent from every count, and indistinguishable
    # from text that was never ingested. Losing derived structure is merely
    # expensive, and a re-index fixes it.
    #
    # Two things the invariant does NOT license. The chunk's own embedding
    # failing still fails the chunk, because a passage with no vector IS the
    # unretrievable text above. And nothing invents structure to paper over a
    # failure: a placeholder is indistinguishable from genuine extracted
    # structure once stored, so an outage mid-run would poison the graph
    # permanently. Derived failures are dropped and counted, never faked.
    #
    # Where a failure lands decides how it is handled. Before the passage is
    # written, the chunk can still be skipped. After it is written, nothing may
    # raise -- an exception there leaves the passage stored while reporting the
    # chunk as skipped, and a caller comparing posted against indexed counts
    # then fires on a mismatch that is wrong about what is actually there.

    async def index_text(
        self,
        text: str,
        metadata: Optional[Union[Dict[str, Any], DocumentMetadata]] = None,
        space: Optional[str] = None,
        context: Optional[DocumentContext] = None,
    ) -> List[Dict[str, Any]]:
        """Chunk a whole document and index the chunks.

        Chunks are processed in batches of ``max_concurrent_chunks``. Within a
        batch the LLM and embedding calls run concurrently, which is where nearly
        all the wall-clock time goes; graph writes are then applied in order.

        Coreference context is threaded at batch granularity: a chunk sees the
        canonical entity names discovered by every earlier batch, but not by its
        own batch-mates. Set ``max_concurrent_chunks=1`` to recover strict
        per-chunk context at the cost of speed.
        """
        meta_obj = metadata if isinstance(metadata, DocumentMetadata) else DocumentMetadata.from_dict(metadata or {})
        chunks = self.chunker(text)
        context = (
            DocumentContext(
                title=context.title or meta_obj.document,
                source=context.source or meta_obj.source,
                summary=context.summary,
                known_entities=list(context.known_entities),
            )
            if context is not None
            else DocumentContext(title=meta_obj.document, source=meta_obj.source)
        )
        batch_size = max(1, self.config.max_concurrent_chunks)

        # Re-indexing replaces rather than appends. Without this a refresh
        # duplicates every chunk and inflates relation weight, so a document seen
        # twice reads as independently corroborated.
        key = meta_obj.doc_key or document_key(meta_obj.source, meta_obj.document)
        existing = await self.store.find_document_chunks(key, space=space or meta_obj.space or self.config.space)
        if existing:
            incoming = [content_hash(c) for c in chunks]
            unchanged = [e["content_hash"] for e in existing] == incoming
            if unchanged and self.config.skip_unchanged_documents:
                logger.info("Document %r unchanged (%d chunks); skipping re-index.", key, len(chunks))
                return []
            removed = await self.store.delete_document_chunks(
                key, space=space or meta_obj.space or self.config.space
            )
            logger.info(
                "Re-indexing %r: replaced %d chunks, %d mentions, %d entities now dormant.",
                key, removed["chunks"], removed["mentions"], removed["dormant"],
            )

        results: List[Dict[str, Any]] = []
        skipped: List[BaseException] = []
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            metas = [
                DocumentMetadata.from_dict({**meta_obj.to_dict(), "paragraph": start + offset + 1})
                for offset in range(len(batch))
            ]
            # Snapshot the context so every chunk in the batch sees the same one.
            snapshot = DocumentContext(
                title=context.title, source=context.source, summary=context.summary,
                known_entities=list(context.known_entities),
            )
            prepared, failures = await self._prepare_batch([
                (chunk, m, space, snapshot) for chunk, m in zip(batch, metas)
            ])
            skipped.extend(failures)
            written = []
            for item in prepared:
                written.append(await self._write_document(item))
            results.extend(written)

            for res in written:
                for name in res["entities"]:
                    if name not in context.known_entities:
                        context.known_entities.append(name)
            del context.known_entities[: max(0, len(context.known_entities) - self.config.context_entity_limit)]

        self._assert_any_progress(results, skipped, len(chunks))
        return results

    async def index_documents(
        self,
        chunks: Sequence[Tuple[str, Optional[Union[Dict[str, Any], DocumentMetadata]]]],
        space: Optional[str] = None,
        context: Optional[DocumentContext] = None,
    ) -> List[Dict[str, Any]]:
        """Index pre-chunked text concurrently.

        For callers who do their own chunking but still want the parallelism.
        """
        batch_size = max(1, self.config.max_concurrent_chunks)
        results: List[Dict[str, Any]] = []
        skipped: List[BaseException] = []
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            prepared, failures = await self._prepare_batch([
                (text, meta, space, context) for text, meta in batch
            ])
            skipped.extend(failures)
            for item in prepared:
                results.append(await self._write_document(item))

        self._assert_any_progress(results, skipped, len(chunks))
        return results

    @staticmethod
    def _assert_any_progress(
        results: List[Dict[str, Any]], skipped: List[BaseException], total: int
    ) -> None:
        """Refuse to report success when nothing was indexed.

        Skipping a bad chunk is recovery; skipping every chunk is an outage, and
        returning an empty list for it would be indistinguishable from indexing
        an empty document.
        """
        if skipped:
            logger.warning("Indexed %d/%d chunks; %d skipped.", len(results), total, len(skipped))
        if total and not results and skipped:
            raise skipped[0]

    async def _prepare_batch(
        self, jobs: Sequence[Tuple[Any, Any, Any, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[BaseException]]:
        """Prepare a batch of chunks concurrently, isolating failures.

        A chunk that fails extraction must not take its batch-mates with it.
        Sequential indexing lost only the offending chunk, and concurrency should
        not weaken that.

        Failures are returned rather than swallowed, so the caller can decide
        whether a partial result is acceptable. Silently returning an empty list
        would let a total outage look like a successful run of an empty corpus.
        """
        outcomes = await asyncio.gather(
            *[self._prepare_document(text, meta, space, ctx) for text, meta, space, ctx in jobs],
            return_exceptions=True,
        )
        prepared, failures = [], []
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                logger.warning(
                    "Skipping chunk (%s): %s", type(outcome).__name__, str(outcome)[:200]
                )
                failures.append(outcome)
                continue
            prepared.append(outcome)
        return prepared, failures

    async def index_document(
        self,
        text: str,
        metadata: Optional[Union[Dict[str, Any], DocumentMetadata]] = None,
        space: Optional[str] = None,
        context: Optional[DocumentContext] = None,
        extraction: Optional[ExtractionResult] = None,
    ) -> Dict[str, Any]:
        """Index one chunk: extract entities/triples, embed, and populate the graph."""
        prepared = await self._prepare_document(
            text, metadata, space, context, extraction=extraction
        )
        return await self._write_document(prepared)

    async def _extract_or_empty(self, text: str, context) -> ExtractionResult:
        """Extraction, with "nothing extractable" treated as a result.

        ``ExtractionError`` means the extractor looked and found nothing it was
        willing to write -- an empty result, a wholly pronominal one, candidates
        that every gate rejected. That is a fact about the passage, not a
        failure of the run, and the chunk and its embedding still belong in the
        corpus. The refusal to invent structure is unchanged: an empty
        extraction writes no entities and no relations.

        Only ExtractionError. A timeout, a dropped connection, a malformed
        response and an entity-free passage are different events, and widening
        this to Exception would let a dead extraction model read as a corpus
        with no entities in it -- silently, which is worse than the bug this
        fixes. Everything else propagates and still costs the chunk.
        """
        try:
            return await self.extractor.extract_from_text(text, context=context)
        except ExtractionError as e:
            logger.info(
                "No extractable structure in chunk (%d chars); storing the passage "
                "without entities: %s", len(text), str(e)[:160],
            )
            return ExtractionResult(entities=[], triples=[])

    async def _prepare_document(
        self,
        text: str,
        metadata: Optional[Union[Dict[str, Any], DocumentMetadata]],
        space: Optional[str],
        context: Optional[DocumentContext],
        extraction: Optional[ExtractionResult] = None,
    ) -> Dict[str, Any]:
        """Do the network-bound work for one chunk. Touches no database state.

        Kept free of writes so it can run concurrently without racing on entity
        resolution.
        """
        meta_obj = metadata if isinstance(metadata, DocumentMetadata) else DocumentMetadata.from_dict(metadata or {})
        target_space = space or meta_obj.space or self.config.space
        self._sync_extractor_rules()

        if context is None and (meta_obj.document or meta_obj.source):
            context = DocumentContext(title=meta_obj.document, source=meta_obj.source)

        # When caller-supplied extraction is passed directly, validate it
        # without touching shared extractor callbacks or making a chat-LLM call.
        if extraction is not None:
            doc_emb = await self.llm.get_embedding(text)
            coerced = self.extractor._coerce_extraction(extraction)
            if coerced is None or not (coerced.entities or coerced.triples):
                extraction = ExtractionResult(entities=[], triples=[])
            elif self.config.validate_external_extraction:
                try:
                    extraction = self.extractor._validate(coerced)
                except ExtractionError as e:
                    logger.info(
                        "Supplied extraction had no valid structure in chunk (%d chars); "
                        "storing the passage without entities: %s",
                        len(text), str(e)[:160],
                    )
                    extraction = ExtractionResult(entities=[], triples=[])
            else:
                extraction = coerced
        else:
            # The chunk embedding and the extraction are independent -- which is
            # the whole point here. The vector channel never needed entities, so a
            # passage the extractor can make nothing of is still a passage a reader
            # should reach by meaning.
            doc_emb, extraction = await asyncio.gather(
                self.llm.get_embedding(text),
                self._extract_or_empty(text, context),
            )
        extraction_empty = not (extraction.entities or extraction.triples)

        entity_texts = [
            f"{e.name} ({e.type}): {e.description}" + (f" Also known as: {', '.join(e.aliases)}." if e.aliases else "")
            for e in extraction.entities
        ]

        # Triple endpoints the extractor did not return as full entities.
        known = {e.name.lower() for e in extraction.entities}
        for e in extraction.entities:
            known.update(a.lower() for a in e.aliases)
        missing: List[str] = []
        for triple in extraction.triples:
            for endpoint in (triple.subject, triple.object):
                if endpoint.lower() not in known and endpoint not in missing:
                    missing.append(endpoint)

        rel_texts = [
            f"{t.subject} {t.predicate} {t.object}. {t.description or ''}".strip()
            for t in extraction.triples
        ] if (self.config.embed_relations and extraction.triples) else []

        # These three are embeddings of what the extractor *derived*. The
        # chunk's own vector is already in hand from the gather above, and it
        # is the only one the passage needs to be retrievable -- so losing
        # these is the same class of event as losing the extraction, and is
        # handled the same way: keep the passage, write no structure.
        #
        # Writing the structure with missing vectors was the alternative and is
        # worse. An entity stored without an embedding is invisible to the
        # similarity search that is the main way entities are found, while
        # looking complete in the graph, and no later re-index would notice.
        # Dropping it means a re-index restores it in full.
        embeddings_degraded = False
        try:
            entity_embs, stub_embs, rel_embs = await asyncio.gather(
                self.llm.get_embeddings(entity_texts),
                self.llm.get_embeddings(missing),
                self.llm.get_embeddings(rel_texts),
            )
        except EmbeddingError as e:
            logger.warning(
                "Could not embed the structure extracted from a chunk (%d entities, "
                "%d triples); storing the passage without it: %s",
                len(extraction.entities), len(extraction.triples), str(e)[:200],
            )
            extraction = ExtractionResult(entities=[], triples=[])
            entity_embs, stub_embs, rel_embs = [], [], []
            missing = []
            extraction_empty = True
            embeddings_degraded = True

        return {
            "text": text, "meta": meta_obj, "space": target_space,
            "doc_emb": doc_emb, "extraction": extraction,
            "extraction_empty": extraction_empty,
            "embeddings_degraded": embeddings_degraded,
            "entity_embs": entity_embs, "missing": missing, "stub_embs": stub_embs,
            "rel_embs": list(rel_embs) or [None] * len(extraction.triples),
        }

    async def _write_document(self, prepared: Dict[str, Any]) -> Dict[str, Any]:
        """Apply one prepared chunk to the graph.

        Runs serially with respect to other chunks. Entity resolution is a
        read-modify-write against a uniqueness index, so concurrent writers would
        race and could split an entity that should have merged.
        """
        meta_obj: DocumentMetadata = prepared["meta"]
        target_space: str = prepared["space"]
        extraction: ExtractionResult = prepared["extraction"]

        # Identity travels with the chunk so a later re-index can find and
        # replace it rather than appending a second copy.
        stamped = DocumentMetadata.from_dict(meta_obj.to_dict())
        stamped.doc_key = meta_obj.doc_key or document_key(meta_obj.source, meta_obj.document)
        stamped.content_hash = content_hash(prepared["text"])
        doc_vertex = await self.store.add_document(
            prepared["text"], prepared["doc_emb"], stamped, space=target_space
        )

        # Everything from here on is derived, and the passage is already
        # written. Nothing below may raise past this point: an exception here
        # would leave the passage in the corpus and report the chunk as
        # skipped, which is worse than losing it outright -- the caller's
        # posted-against-indexed check would then fire on a mismatch that is
        # actively wrong about what is stored. Failures are counted and
        # reported instead, and a re-index restores what they cost.
        structure_errors: List[BaseException] = []

        raw_doc_t_created = (meta_obj.extra or {}).get("t_created")
        doc_believed_at = _parse_instant(raw_doc_t_created) if raw_doc_t_created else None

        entity_vertex_map: Dict[str, Vertex] = {}
        for entity, emb in zip(extraction.entities, prepared["entity_embs"]):
            try:
                e_vertex = await self.store.upsert_entity(
                    name=entity.name,
                    entity_type=entity.type,
                    description=entity.description,
                    embedding=emb,
                    space=target_space,
                    aliases=entity.aliases,
                    believed_at=doc_believed_at,
                )
            except Exception as e:
                structure_errors.append(e)
                continue
            entity_vertex_map[entity.name.lower()] = e_vertex
            for alias in entity.aliases:
                entity_vertex_map.setdefault(alias.lower(), e_vertex)

        for name, emb in zip(prepared["missing"], prepared["stub_embs"]):
            if name.lower() not in entity_vertex_map:
                try:
                    entity_vertex_map[name.lower()] = await self.store.upsert_entity(
                        name,
                        "Concept",
                        "",
                        emb,
                        space=target_space,
                        believed_at=doc_believed_at,
                    )
                except Exception as e:
                    structure_errors.append(e)

        active_funcs = self._sync_extractor_rules()
        added_relations, superseded, superseded_details = [], [], []
        for triple, rel_emb in zip(extraction.triples, prepared["rel_embs"]):
            subj_vertex = entity_vertex_map.get(triple.subject.lower())
            obj_vertex = entity_vertex_map.get(triple.object.lower())
            if subj_vertex is None or obj_vertex is None:
                continue
            try:
                edge = await self.store.add_relation(
                    subj_vertex, obj_vertex, triple.predicate, triple.description,
                    space=target_space, embedding=rel_emb,
                    negated=triple.negated, confidence=triple.confidence,
                    valid_from=triple.valid_from, valid_to=triple.valid_to,
                    source_chunk=doc_vertex.id,
                    t_created=doc_believed_at,
                )
            except Exception as e:
                structure_errors.append(e)
                continue
            added_relations.append(edge)

            # Supersession is enrichment of a relation that is now stored, and
            # contradiction detection inside it is an LLM call -- the flakiest
            # thing in the write path. Losing it must not lose the relation, so
            # this is caught around the whole block rather than around the
            # write above.
            declared: List[str] = []
            try:
                pol_details = await self.store.supersede_opposite_polarity(
                    subj_vertex.id, obj_vertex.id, triple.predicate,
                    triple.negated, edge.id, space=target_space,
                )
                if pol_details:
                    pol_ids = [d["id"] for d in pol_details]
                    declared.extend(pol_ids)
                    superseded.extend(pol_ids)
                    superseded_details.extend(pol_details)

                if self.config.exclusive_predicate_groups:
                    excl_ids = await self.store.supersede_conflicting(
                        subj_vertex.id, obj_vertex.id, triple.predicate, edge.id,
                        self.config.exclusive_predicate_groups, space=target_space,
                    )
                    if excl_ids:
                        declared.extend(excl_ids)
                        superseded.extend(excl_ids)
                        subj_name = (subj_vertex.payload or {}).get("name", str(subj_vertex.id))
                        obj_name = (obj_vertex.payload or {}).get("name", str(obj_vertex.id))
                        for eid in excl_ids:
                            old_edge = await self.store.client.get_edge(
                                "relations", realm=self.store.realm, edge_id=str(eid)
                            )
                            superseded_details.append({
                                "id": str(eid),
                                "subject": subj_name,
                                "predicate": old_edge.relation_type if old_edge else triple.predicate,
                                "old_object": obj_name,
                                "closed_by_edge_id": str(edge.id),
                                "reason": "exclusive_predicate_group",
                            })

                if active_funcs and not triple.negated:
                    func_details = await self.store.supersede_functional(
                        subj_vertex.id, obj_vertex.id, triple.predicate, edge.id,
                        active_funcs, space=target_space,
                    )
                    if func_details:
                        func_ids = [d["id"] for d in func_details]
                        declared.extend(func_ids)
                        superseded.extend(func_ids)
                        superseded_details.extend(func_details)

                # The declarative passes only fire on polarity flips, declared
                # exclusive pairs, or functional predicates. Ask the model only
                # about what remains unresolved.
                if self.config.contradiction_detection and not declared:
                    candidates = [
                        c for c in await self.store.find_contradiction_candidates(
                            subj_vertex.id, edge.id,
                            limit=self.config.contradiction_candidates,
                            space=target_space)
                        if c["id"] not in set(superseded)
                    ]
                    contradicted = await self.extractor.detect_contradictions(
                        f"{subj_vertex.payload.get('name', subj_vertex.id)} "
                        f"-[{triple.predicate}]-> "
                        f"{obj_vertex.payload.get('name', obj_vertex.id)}"
                        + (f": {triple.description}" if triple.description else ""),
                        candidates,
                    )
                    closed_llm = await self.store.mark_superseded(
                        contradicted, edge.id, space=target_space)
                    if closed_llm:
                        superseded.extend(closed_llm)
                        cand_by_id = {str(c["id"]): c for c in candidates}
                        subj_name = (subj_vertex.payload or {}).get("name", str(subj_vertex.id))
                        for eid in closed_llm:
                            c_info = cand_by_id.get(str(eid), {})
                            old_to_id = c_info.get("to_id")
                            old_obj_v = (
                                await self.store.client.get_vertex(
                                    "entities",
                                    realm=self.store.realm,
                                    vertex_id=str(old_to_id),
                                    payload_fields=["name"],
                                    include_embedding=False,
                                )
                                if old_to_id else None
                            )
                            old_obj_name = (
                                (old_obj_v.payload or {}).get("name", str(old_to_id))
                                if old_obj_v else str(old_to_id or "")
                            )
                            superseded_details.append({
                                "id": str(eid),
                                "subject": subj_name,
                                "predicate": c_info.get("relation_type", ""),
                                "old_object": old_obj_name,
                                "closed_by_edge_id": str(edge.id),
                                "reason": "contradiction_detection",
                            })
            except Exception as e:
                structure_errors.append(e)

        # Link the chunk to every entity it mentions, populating doc_mentions.
        mentioned = {v.id: v for v in entity_vertex_map.values()}
        mentions = 0
        for e_vertex in mentioned.values():
            try:
                if await self.store.add_doc_mention(doc_vertex, e_vertex, space=target_space):
                    mentions += 1
            except Exception as e:
                structure_errors.append(e)

        if mentioned:
            try:
                await self.store.refresh_dormancy(list(mentioned), space=target_space)
            except Exception as e:
                structure_errors.append(e)

        if superseded:
            try:
                await self.store.mark_concepts_dirty_for_items(
                    relation_ids=[str(s) for s in superseded],
                    space=target_space,
                    refresh_dormancy=True,
                )
            except Exception as e:
                logger.debug("Concept dirty refresh after supersession skipped: %s", e)

        if self.config.auto_ground_on_index and (mentioned or added_relations):
            try:
                self.concept_builder.llm = self.llm
                ent_items = [
                    {
                        "id": str(v.id),
                        "kind": "entity",
                        "name": (v.payload or {}).get("name", ""),
                        "type": (v.payload or {}).get("type", "Concept"),
                        "description": (v.payload or {}).get("description", ""),
                        "embedding": list(v.embedding) if v.embedding is not None else None,
                    }
                    for v in mentioned.values()
                ]
                ent_names = {str(v.id): (v.payload or {}).get("name", str(v.id)) for v in mentioned.values()}
                rel_items = [
                    {
                        "id": str(re_obj.id),
                        "kind": "relation",
                        "from_id": str(re_obj.from_id),
                        "to_id": str(re_obj.to_id),
                        "src_name": ent_names.get(str(re_obj.from_id), str(re_obj.from_id)),
                        "tgt_name": ent_names.get(str(re_obj.to_id), str(re_obj.to_id)),
                        "predicate": re_obj.relation_type,
                        "description": (re_obj.payload or {}).get("description", ""),
                        "negated": bool((re_obj.payload or {}).get("negated", False)),
                        "embedding": list(re_obj.embedding) if re_obj.embedding is not None else None,
                    }
                    for re_obj in added_relations
                ]
                await self.concept_builder.auto_ground_items(
                    ent_items, rel_items, space=target_space
                )
            except Exception as e:
                structure_errors.append(e)

        if structure_errors:
            logger.warning(
                "Chunk %s stored, but %d of its structural writes failed; a re-index "
                "restores them. First: %s: %s",
                doc_vertex.id, len(structure_errors),
                type(structure_errors[0]).__name__, str(structure_errors[0])[:200],
            )

        superseded_ids = list(dict.fromkeys(str(s) for s in superseded))
        deduped_details: List[Dict[str, Any]] = []
        seen_detail_ids: Set[str] = set()
        for detail in superseded_details:
            did = str(detail.get("id"))
            if did not in seen_detail_ids:
                seen_detail_ids.add(did)
                deduped_details.append(detail)

        return {
            "document_id": doc_vertex.id,
            # Lets a caller count these and tell "nothing extractable here"
            # apart from "never indexed", which the skip path made
            # indistinguishable.
            "extraction_empty": bool(prepared.get("extraction_empty",
                                                  not (extraction.entities or extraction.triples))),
            # Distinct from extraction_empty, which says no structure was
            # written. This says why: the extractor found structure and its
            # embeddings could not be obtained. Countable, so a caller can see
            # the difference between a corpus with little structure and an
            # embedding endpoint that is refusing work.
            "embeddings_degraded": bool(prepared.get("embeddings_degraded", False)),
            # Structural writes that failed after the passage was stored. Zero
            # on a healthy run. Aggregate it: a corpus that indexed every chunk
            # with structure_errors on every chunk is complete and useless, and
            # no other count in this dict would say so.
            "structure_errors": len(structure_errors),
            "entities_extracted": len(extraction.entities),
            "triples_extracted": len(extraction.triples),
            "relations_added": len(added_relations),
            "relations_superseded": len(superseded_ids),
            "added_edge_ids": [str(e.id) for e in added_relations],
            "superseded_ids": superseded_ids,
            "superseded_details": deduped_details,
            "mentions_added": mentions,
            "negated_relations": sum(1 for t in extraction.triples if t.negated),
            "entities": [e.name for e in extraction.entities],
            "metadata": meta_obj.to_dict()
        }

    # ------------------------------------------------------------- communities

    async def build_communities(self, space: Optional[str] = None) -> Dict[str, Any]:
        """Cluster the entity graph and summarise each cluster.

        Run this after indexing. Corpus-level questions are answered from these
        summaries: no single passage contains the answer to "what are the main
        themes here?", so retrieving passages cannot produce one.

        Communities are derived data and are rebuilt wholesale, replacing any
        previous clustering for the space.
        """
        target_space = space or self.config.space
        entities, relations = await self.store.graph_snapshot(space=target_space)
        if not entities:
            return {"communities": 0, "entities": 0, "skipped": 0, "reason": "no entities"}

        by_id = {e["id"]: e for e in entities}
        edges = [
            (
                r["from_id"], r["to_id"],
                float(r.get("weight", 1)) * (self.config.negated_relation_weight if r["negated"] else 1.0),
            )
            for r in relations
            if r["from_id"] in by_id and r["to_id"] in by_id
        ]

        assignment = self.community_detector(
            [e["id"] for e in entities], edges, resolution=self.config.community_resolution
        ) if _accepts_resolution(self.community_detector) else self.community_detector(
            [e["id"] for e in entities], edges
        )

        groups = group_by_community(assignment, min_size=self.config.community_min_size)
        # Largest first, so a truncated build still covers the most significant clusters.
        ordered = sorted(groups.items(), key=lambda kv: -len(kv[1]))
        capped = ordered[: self.config.max_communities]
        if len(ordered) > len(capped):
            logger.warning(
                "Detected %d communities; summarising the %d largest (max_communities).",
                len(ordered), len(capped),
            )

        await self.store.clear_communities(space=target_space)

        rels_by_member: Dict[str, List[Dict[str, Any]]] = {}
        for r in relations:
            rels_by_member.setdefault(r["from_id"], []).append(r)

        built, skipped = 0, 0
        built_vertices: Dict[Any, Any] = {}
        first_failure: Optional[BaseException] = None
        used_titles: Dict[str, int] = {}
        for community_id, member_ids in capped:
            members = set(member_ids)
            member_entities = [by_id[m] for m in member_ids if m in by_id]
            member_relations = [
                {
                    "src": by_id[r["from_id"]]["name"], "tgt": by_id[r["to_id"]]["name"],
                    "predicate": r["predicate"], "description": r["description"],
                    "weight": r["weight"], "negated": r["negated"],
                }
                for m in member_ids
                for r in rels_by_member.get(m, [])
                if r["to_id"] in members
            ]

            try:
                report = await self.reporter.summarise(member_entities, member_relations)
                text = report_to_text(report)
                embedding = await self.llm.get_embedding(text)
                vertex = await self.store.add_community(
                    key=f"c{community_id}",
                    title=self._disambiguate_title(report.title, member_entities, used_titles),
                    summary=report.summary,
                    embedding=embedding,
                    rating=report.rating,
                    findings=[f.model_dump() for f in report.findings],
                    entity_ids=member_ids,
                    space=target_space,
                )
                built_vertices[community_id] = (vertex, report)
                built += 1
            except RAGError as e:
                # One unusable report should not abandon the whole build.
                logger.warning("Skipping community %s: %s", community_id, e)
                first_failure = first_failure or e
                skipped += 1

        # Same rule as indexing: skipping some communities is recovery, skipping
        # every one is an outage and must not be reported as a completed build.
        if capped and built == 0 and first_failure is not None:
            raise first_failure

        levels_built = {0: built}
        if self.config.community_levels > 1 and built > 1:
            levels_built.update(await self._build_community_hierarchy(
                assignment, edges, built_vertices, target_space))

        concept_bridges = 0
        try:
            concept_bridges = await self.store.refresh_community_concept_bridges(
                space=target_space
            )
        except Exception as e:
            logger.debug("Community-to-concept bridge refresh skipped: %s", e)

        return {
            "communities": sum(levels_built.values()),
            "levels": levels_built,
            "skipped": skipped,
            "detected": len(ordered),
            "entities": len(entities),
            "relations": len(relations),
            "community_concept_bridges": concept_bridges,
        }

    # ---------------------------------------------------------------- concepts

    async def upsert_concept(
        self,
        concept: Union[Concept, Dict[str, Any]],
        space: Optional[str] = None,
    ) -> Concept:
        """Create or update a single Concept vertex (embedding it automatically)."""
        c_obj = concept if isinstance(concept, Concept) else Concept.model_validate(concept)
        emb = await self.llm.get_embedding(concept_embed_text(c_obj))
        v = await self.store.upsert_concept(c_obj, emb, space=space)
        return self.store.vertex_to_concept(v)

    async def link_concepts(
        self,
        source: str,
        target: str,
        relation_type: str,
        *,
        confidence: float = 1.0,
        rationale: str = "",
        origin: str = "seeded",
        space: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Link two concepts via hierarchy (``is_a`` / ``part_of``) or association."""
        src_v = await self.store.resolve_concept(source, space=space, include_dormant=True)
        tgt_v = await self.store.resolve_concept(target, space=space, include_dormant=True)
        if src_v is None:
            raise ValueError(f"Source concept {source!r} not found.")
        if tgt_v is None:
            raise ValueError(f"Target concept {target!r} not found.")
        rel = (relation_type or "").strip().lower()
        if rel in CONCEPT_HIERARCHY_RELATIONS:
            edge = await self.store.link_concept_hierarchy(
                str(src_v.id),
                str(tgt_v.id),
                rel,
                confidence=confidence,
                rationale=rationale,
                origin=origin,
                space=space,
            )
            await self.store.recompute_concept_depths(space=space)
            edge_kind = "hierarchy"
        elif rel in CONCEPT_ASSOCIATION_RELATIONS:
            edge = await self.store.link_concept_association(
                str(src_v.id),
                str(tgt_v.id),
                rel,
                confidence=confidence,
                rationale=rationale,
                origin=origin,
                space=space,
            )
            edge_kind = "association"
        else:
            raise ValueError(
                f"Unknown concept link relation_type {relation_type!r}. Expected one of "
                f"{CONCEPT_HIERARCHY_RELATIONS + CONCEPT_ASSOCIATION_RELATIONS}."
            )
        return {
            "edge_id": str(edge.id),
            "kind": edge_kind,
            "source_id": str(src_v.id),
            "target_id": str(tgt_v.id),
            "relation_type": rel,
        }

    async def ground_entity_to_concept(
        self,
        entity_id_or_name: str,
        concept_id_or_name: str,
        relation_type: str = "instance_of",
        *,
        confidence: float = 1.0,
        rationale: str = "",
        origin: str = "seeded",
        space: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Attach a concrete entity (by ID or name) to a Concept."""
        raw_ent = str(entity_id_or_name or "").strip()
        ent_v = None
        if raw_ent.isdigit():
            ent_v = await self.store.client.get_vertex(
                "entities", realm=self.store.realm, vertex_id=raw_ent, include_embedding=False
            )
        if ent_v is None:
            ent_v = await self.store.find_entity_by_name(
                raw_ent, space=self.store.resolve_concept_data_space(space)
            )
        if ent_v is None:
            raise ValueError(f"Entity {entity_id_or_name!r} not found.")
        c_v = await self.store.resolve_concept(concept_id_or_name, space=space, include_dormant=True)
        if c_v is None:
            raise ValueError(f"Concept {concept_id_or_name!r} not found.")
        edge = await self.store.ground_entity_to_concept(
            str(ent_v.id),
            str(c_v.id),
            relation_type,
            confidence=confidence,
            rationale=rationale,
            origin=origin,
            space=space,
        )
        return {
            "edge_id": str(edge.id),
            "entity_id": str(ent_v.id),
            "concept_id": str(c_v.id),
            "relation_type": edge.relation_type,
        }

    async def ground_relation_to_concept(
        self,
        relation_id: str,
        concept_id_or_name: str,
        relation_type: str = "supports",
        *,
        confidence: float = 1.0,
        rationale: str = "",
        origin: str = "seeded",
        space: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Attach a concrete relation edge (by ID) to a Concept with stance ``supports`` or ``contradicts``."""
        c_v = await self.store.resolve_concept(concept_id_or_name, space=space, include_dormant=True)
        if c_v is None:
            raise ValueError(f"Concept {concept_id_or_name!r} not found.")
        edge = await self.store.ground_relation_to_concept(
            str(relation_id),
            str(c_v.id),
            relation_type,
            confidence=confidence,
            rationale=rationale,
            origin=origin,
            space=space,
        )
        return {
            "edge_id": str(edge.id),
            "relation_id": str(relation_id),
            "concept_id": str(c_v.id),
            "relation_type": edge.relation_type,
        }

    async def seed_concepts(
        self,
        concepts: Sequence[Union[Concept, Dict[str, Any]]],
        hierarchy: Optional[Sequence[Union[ConceptLink, Dict[str, Any]]]] = None,
        associations: Optional[Sequence[Union[ConceptLink, Dict[str, Any]]]] = None,
        *,
        space: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Idempotently seed a domain concept ontology (concepts, DAG hierarchy, lateral links)."""
        seeded_ids: Dict[str, str] = {}
        for item in concepts:
            c_obj = item if isinstance(item, Concept) else Concept.model_validate(item)
            if not c_obj.origin:
                c_obj = c_obj.model_copy(update={"origin": "seeded"})
            else:
                c_obj = c_obj.model_copy(update={"origin": "seeded"})
            stored = await self.upsert_concept(c_obj, space=space)
            if stored.id is not None:
                seeded_ids[stored.name] = stored.id

        hier_count = 0
        for link in hierarchy or []:
            l_obj = link if isinstance(link, ConceptLink) else ConceptLink.model_validate(link)
            await self.link_concepts(
                l_obj.source,
                l_obj.target,
                l_obj.relation_type,
                confidence=l_obj.confidence,
                rationale=l_obj.rationale,
                origin="seeded",
                space=space,
            )
            hier_count += 1

        assoc_count = 0
        for link in associations or []:
            l_obj = link if isinstance(link, ConceptLink) else ConceptLink.model_validate(link)
            await self.link_concepts(
                l_obj.source,
                l_obj.target,
                l_obj.relation_type,
                confidence=l_obj.confidence,
                rationale=l_obj.rationale,
                origin="seeded",
                space=space,
            )
            assoc_count += 1

        if hier_count > 0:
            await self.store.recompute_concept_depths(space=space)
        await self.store.refresh_concept_telemetry_and_dormancy(
            concept_ids=list(seeded_ids.values()), space=space
        )
        return {
            "concepts_seeded": len(seeded_ids),
            "concept_ids": seeded_ids,
            "hierarchy_links": hier_count,
            "association_links": assoc_count,
        }

    async def build_concepts(
        self,
        space: Optional[str] = None,
        *,
        synthesize_dossiers: bool = False,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Run the 3-stage incremental semantic concept induction, grounding, and dossier build."""
        self.concept_builder.llm = self.llm
        return await self.concept_builder.build(
            space=space,
            synthesize_dossiers=synthesize_dossiers,
            force=force,
        )

    async def list_concepts(
        self,
        space: Optional[str] = None,
        *,
        include_dormant: bool = False,
        kind: Optional[str] = None,
        origin: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List concepts in the resolved concept scope as structured dicts."""
        vertices = await self.store.list_concepts(
            space=space,
            include_dormant=include_dormant,
            kind=kind,
            origin=origin,
        )
        out = [self.store.vertex_to_concept(v).model_dump() for v in vertices]
        out.sort(key=lambda c: (c["depth"], -c["telemetry"]["salience"], c["name"].lower()))
        return out

    async def get_concept(
        self,
        name_or_id: str,
        *,
        include_grounding: bool = True,
        include_dormant: bool = False,
        space: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Inspect one concept including its hierarchy parents/children, lateral links, and grounding."""
        v = await self.store.resolve_concept(
            name_or_id, space=space, include_dormant=include_dormant
        )
        if v is None:
            return None
        concept = self.store.vertex_to_concept(v)
        cid = str(v.id)
        all_concepts = {
            str(cv.id): self.store.vertex_to_concept(cv)
            for cv in await self.store.list_concepts(space=space, include_dormant=True)
        }
        hier_edges = await self.store.get_concept_hierarchy_edges(space=space)
        assoc_edges = await self.store.get_concept_association_edges(space=space)

        parents = []
        children = []
        for e in hier_edges:
            if str(e.from_id) == cid and str(e.to_id) in all_concepts:
                par = all_concepts[str(e.to_id)]
                parents.append({
                    "id": par.id,
                    "name": par.name,
                    "relation_type": e.relation_type,
                    "confidence": float((e.payload or {}).get("confidence", 1.0)),
                    "rationale": str((e.payload or {}).get("rationale") or ""),
                })
            elif str(e.to_id) == cid and str(e.from_id) in all_concepts:
                ch = all_concepts[str(e.from_id)]
                children.append({
                    "id": ch.id,
                    "name": ch.name,
                    "relation_type": e.relation_type,
                    "confidence": float((e.payload or {}).get("confidence", 1.0)),
                    "rationale": str((e.payload or {}).get("rationale") or ""),
                })

        associations = []
        for e in assoc_edges:
            if str(e.from_id) == cid and str(e.to_id) in all_concepts:
                other = all_concepts[str(e.to_id)]
                associations.append({
                    "id": other.id,
                    "name": other.name,
                    "relation_type": e.relation_type,
                    "direction": "out",
                    "confidence": float((e.payload or {}).get("confidence", 1.0)),
                    "rationale": str((e.payload or {}).get("rationale") or ""),
                })
            elif str(e.to_id) == cid and str(e.from_id) in all_concepts:
                other = all_concepts[str(e.from_id)]
                associations.append({
                    "id": other.id,
                    "name": other.name,
                    "relation_type": e.relation_type,
                    "direction": "in",
                    "confidence": float((e.payload or {}).get("confidence", 1.0)),
                    "rationale": str((e.payload or {}).get("rationale") or ""),
                })

        res: Dict[str, Any] = {
            **concept.model_dump(),
            "parents": parents,
            "children": children,
            "associations": associations,
        }
        if include_grounding:
            grounding = await self.store.get_concept_grounding(
                cid, space=space, include_dormant=include_dormant, include_superseded=True
            )
            res["grounding"] = {
                "entities": grounding["entities"],
                "relations": [
                    {k: val for k, val in r.items() if k not in ("edge", "from_vertex", "to_vertex")}
                    for r in grounding["relations"]
                ],
                "communities": grounding["communities"],
                "document_ids": grounding["document_ids"],
            }
        return res

    async def get_concept_hierarchy(
        self,
        space: Optional[str] = None,
        *,
        include_dormant: bool = False,
    ) -> Dict[str, Any]:
        """Return the full concept DAG (roots, nodes, hierarchy edges, and lateral associations)."""
        vertices = await self.store.list_concepts(space=space, include_dormant=include_dormant)
        by_id = {str(v.id): self.store.vertex_to_concept(v) for v in vertices}
        hier_edges = await self.store.get_concept_hierarchy_edges(space=space)
        assoc_edges = await self.store.get_concept_association_edges(space=space)

        has_parent: Set[str] = set()
        hierarchy = []
        for e in hier_edges:
            fid, tid = str(e.from_id), str(e.to_id)
            if fid in by_id and tid in by_id:
                has_parent.add(fid)
                ep = e.payload or {}
                hierarchy.append({
                    "source_id": fid,
                    "source_name": by_id[fid].name,
                    "target_id": tid,
                    "target_name": by_id[tid].name,
                    "relation_type": e.relation_type,
                    "confidence": float(ep.get("confidence", 1.0)),
                    "rationale": str(ep.get("rationale") or ""),
                })

        associations = []
        for e in assoc_edges:
            fid, tid = str(e.from_id), str(e.to_id)
            if fid in by_id and tid in by_id:
                ep = e.payload or {}
                associations.append({
                    "source_id": fid,
                    "source_name": by_id[fid].name,
                    "target_id": tid,
                    "target_name": by_id[tid].name,
                    "relation_type": e.relation_type,
                    "confidence": float(ep.get("confidence", 1.0)),
                    "rationale": str(ep.get("rationale") or ""),
                })

        roots = [
            by_id[cid].model_dump()
            for cid in sorted(by_id, key=lambda k: by_id[k].name.lower())
            if cid not in has_parent
        ]
        nodes = [
            by_id[cid].model_dump()
            for cid in sorted(by_id, key=lambda k: (by_id[k].depth, by_id[k].name.lower()))
        ]
        return {
            "concept_scope": self.config.concept_scope,
            "roots": roots,
            "nodes": nodes,
            "hierarchy": hierarchy,
            "associations": associations,
        }

    # ---------------------------------------------- automatic ontology discovery

    async def get_ontology(self, space: Optional[str] = None) -> OntologySpec:
        """Load the persisted versioned :class:`OntologySpec` from PostgreSQL via post-graph."""
        return await self.store.get_ontology_spec(space=space)

    async def discover_ontology(
        self,
        space: Optional[str] = None,
        *,
        auto_apply: str = "none",
        min_confidence: Optional[float] = None,
        reconcile_existing: bool = False,
    ) -> OntologyProposal:
        """Run hybrid graph-statistics + LLM ontology discovery over the graph.

        ``auto_apply`` controls governance:
        - ``"none"`` (default): read-only shadow proposal; call :meth:`apply_ontology` to promote.
        - ``"safe"``: auto-applies only low-risk additive items (slots, signatures, vocabulary, disjointness).
        - ``"all"``: auto-applies all risk tiers above ``min_confidence``.
        """
        mode = (auto_apply or "none").strip().lower()
        if mode not in ("none", "safe", "all"):
            raise ValueError(
                f"Invalid auto_apply mode {auto_apply!r}. Expected 'none', 'safe', or 'all'."
            )
        self.ontology_discoverer.llm = self.llm
        proposal = await self.ontology_discoverer.discover(space=space)
        if mode == "safe":
            receipt = await self.apply_ontology(
                proposal,
                min_confidence=min_confidence,
                allowed_risk_tiers=("low",),
                reconcile_existing=reconcile_existing,
                space=space,
            )
            proposal.stats["auto_apply_receipt"] = receipt
        elif mode == "all":
            receipt = await self.apply_ontology(
                proposal,
                min_confidence=min_confidence,
                allowed_risk_tiers=("low", "medium", "high"),
                reconcile_existing=reconcile_existing,
                space=space,
            )
            proposal.stats["auto_apply_receipt"] = receipt
        return proposal

    async def apply_ontology(
        self,
        proposal: Union[OntologyProposal, Dict[str, Any]],
        *,
        min_confidence: Optional[float] = None,
        allowed_risk_tiers: Optional[Sequence[str]] = None,
        reconcile_existing: bool = False,
        space: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Promote approved items from *proposal* into PostgreSQL and activate runtime rules."""
        prop_obj = (
            proposal
            if isinstance(proposal, OntologyProposal)
            else OntologyProposal.model_validate(proposal)
        )
        self.ontology_applier.llm = self.llm
        receipt = await self.ontology_applier.apply(
            prop_obj,
            min_confidence=min_confidence,
            allowed_risk_tiers=allowed_risk_tiers,
            reconcile_existing=reconcile_existing,
            space=space,
        )
        saved = await self.store.get_ontology_spec(space=space)
        await self._activate_ontology_spec(saved, space=space)
        return receipt

    async def audit_ontology(
        self,
        space: Optional[str] = None,
        *,
        include_llm_analysis: bool = True,
    ) -> OntologyAuditReport:
        """Audit the graph against the promoted ontology (structural + optional LLM analysis)."""
        self.ontology_auditor.llm = self.llm
        return await self.ontology_auditor.audit(
            space=space,
            include_llm_analysis=include_llm_analysis,
        )

    async def _build_community_hierarchy(self, assignment, edges,
                                         built_vertices, target_space):
        """Levels above L0 by recursive supergraph clustering.

        Each level clusters the supergraph of the one below -- one node per
        cluster, edge weights summed across the cut -- which is what makes the
        hierarchy genuinely nested: a resolution ladder over the original
        graph carries no such guarantee, and a non-nested "hierarchy" poisons
        every drill-down. Parent reports are synthesised from child reports,
        and a parent is as important as its most important child.
        """
        levels: Dict[int, int] = {}
        # supergraph of L0: node per built cluster label
        label_of = dict(assignment)                     # entity -> L0 label
        current: Dict[Any, Any] = dict(built_vertices)  # label -> (vertex, report)
        current_edges: Dict[tuple, float] = {}
        for a, b, w in edges:
            la, lb = label_of.get(a), label_of.get(b)
            if la is None or lb is None or la == lb:
                continue
            if la not in current or lb not in current:
                continue
            k = (la, lb) if str(la) <= str(lb) else (lb, la)
            current_edges[k] = current_edges.get(k, 0.0) + float(w)

        for level in range(1, self.config.community_levels):
            nodes = list(current.keys())
            if len(nodes) <= 1:
                break
            super_edges = [(a, b, w) for (a, b), w in sorted(
                current_edges.items(), key=lambda kv: str(kv[0]))]
            sub_assignment = self.community_detector(nodes, super_edges,
                resolution=self.config.community_resolution)                 if _accepts_resolution(self.community_detector)                 else self.community_detector(nodes, super_edges)
            groups = group_by_community(sub_assignment, min_size=2)
            if not groups or len(groups) >= len(nodes):
                break                                   # no real coarsening
            built_here = 0
            next_level: Dict[Any, Any] = {}
            parent_of: Dict[Any, Any] = {}
            used: Dict[str, int] = {}
            for gid, member_labels in sorted(groups.items(),
                                             key=lambda kv: -len(kv[1])):
                children = [current[m] for m in member_labels if m in current]
                if len(children) < 2:
                    continue
                try:
                    parent_report = await self.reporter.summarise_reports(
                        [rep for _v, rep in children])
                    parent_report.rating = max(
                        (rep.rating for _v, rep in children), default=parent_report.rating)
                    text = report_to_text(parent_report)
                    embedding = await self.llm.get_embedding(text)
                    parent_vertex = await self.store.add_community(
                        key=f"l{level}c{gid}",
                        title=self._disambiguate_title(parent_report.title, [], used),
                        summary=parent_report.summary,
                        embedding=embedding,
                        level=level,
                        rating=parent_report.rating,
                        findings=[f.model_dump() for f in parent_report.findings],
                        entity_ids=[],
                        space=target_space,
                    )
                    for child_vertex, _rep in children:
                        await self.store.add_community_child(
                            parent_vertex, child_vertex, space=target_space)
                    next_level[gid] = (parent_vertex, parent_report)
                    for m in member_labels:
                        parent_of[m] = gid
                    built_here += 1
                except RAGError as ex:
                    logger.warning("Skipping level-%d community %s: %s", level, gid, ex)
            if not built_here:
                break
            levels[level] = built_here
            # collapse edges onto the new level; orphans (unparented labels)
            # simply do not participate in higher levels
            collapsed: Dict[tuple, float] = {}
            for (a, b), w in current_edges.items():
                pa, pb = parent_of.get(a), parent_of.get(b)
                if pa is None or pb is None or pa == pb:
                    continue
                k = (pa, pb) if str(pa) <= str(pb) else (pb, pa)
                collapsed[k] = collapsed.get(k, 0.0) + w
            current, current_edges = next_level, collapsed
        return levels

    @staticmethod
    def _disambiguate_title(
        title: str, members: List[Dict[str, Any]], used: Dict[str, int]
    ) -> str:
        """Make community titles unique within a build.

        Reports are generated independently, so two distinct clusters can be
        handed the same title. Retrieval then shows the same label twice with no
        way to tell which subgraph is which.
        """
        base = (title or "Community").strip()
        seen = used.get(base, 0)
        used[base] = seen + 1
        if seen == 0:
            return base

        # Qualify with a member that is not already named in the title.
        for entity in members:
            name = str(entity.get("name") or "")
            if name and name.lower() not in base.lower():
                return f"{base} ({name})"
        return f"{base} #{seen + 1}"

    # --------------------------------------------------------------- retrieval

    async def _filter_entities_as_believed_at(
        self,
        entity_pairs: Sequence[Tuple[Any, float]],
        cutoff: datetime,
        *,
        space: Optional[str] = None,
        cache: Optional[Dict[str, Optional[Any]]] = None,
    ) -> List[Tuple[Any, float]]:
        """Gate entity vertices by belief-time *cutoff* and reconstruct historical payloads.

        Excludes entities first introduced strictly after *cutoff* (using explicit
        belief creation stamps, ``Vertex.created_at``, and for unstamped legacy
        vertices, live mentioning ``documents`` via post-graph ``doc_mentions``).
        For surviving entities mutated after *cutoff*, reconstructs their
        pre-cutoff ``name``, ``type``, ``description``, and ``aliases`` from
        post-graph's append-only ``entities_data`` history so post-cutoff prose
        never leaks into historical prompts.
        """
        if not entity_pairs:
            return []

        resolved_cache = cache if cache is not None else {}
        kept: List[Tuple[Any, float]] = []

        for vertex, dist in entity_pairs:
            vid = str(getattr(vertex, "id", ""))
            if vid and vid in resolved_cache:
                cached_v = resolved_cache[vid]
                if cached_v is not None:
                    kept.append((cached_v, dist))
                continue

            v_created = _vertex_belief_created_at(vertex)
            existed = True
            if v_created is not None and v_created > cutoff:
                existed = False
                if vid and not _vertex_has_explicit_belief_created_at(vertex):
                    mention_docs = await self.store.get_entity_mentioning_documents(
                        vid, space=space
                    )
                    for doc_v in mention_docs:
                        doc_created = _vertex_belief_created_at(doc_v)
                        if doc_created is not None and doc_created <= cutoff:
                            existed = True
                            break

            if not existed:
                if vid:
                    resolved_cache[vid] = None
                continue

            reconstructed = vertex
            v_updated = _vertex_belief_updated_at(vertex)
            payload = getattr(vertex, "payload", None)
            needs_history = (
                (v_updated is not None and v_updated > cutoff)
                or (isinstance(payload, dict) and bool(payload.get("description_history")))
            )
            if needs_history and vid:
                history = await self.store.get_entity_history(vid)
                snap = _select_entity_snapshot_at(history, cutoff, payload=payload)
                if snap is not None and isinstance(payload, dict):
                    merged_payload = dict(payload)
                    for field_key in ("name", "type", "description", "aliases"):
                        if field_key in snap and snap[field_key] is not None:
                            merged_payload[field_key] = snap[field_key]
                    reconstructed = _copy_vertex_with_payload(vertex, merged_payload)

            if vid:
                resolved_cache[vid] = reconstructed
            kept.append((reconstructed, dist))

        return kept

    async def query_data(self, question: str, param: Optional[QueryParam] = None) -> Dict[str, Any]:
        """Structured data retrieval API: returns raw retrieved entities, relationships, chunks, and metadata without LLM synthesis."""
        p = param or QueryParam()
        mode = p.mode.lower()
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"Unknown retrieval mode '{p.mode}'. Expected one of {RETRIEVAL_MODES}.")
        direction = (p.direction or "out").lower()
        if direction not in ("out", "in", "both"):
            raise ValueError(
                f"Unknown traversal direction '{p.direction}'. Expected one of ('out', 'in', 'both')."
            )
        target_space = p.space or self.config.space

        if mode == "bypass":
            return {
                "status": "success",
                "message": "Direct query (bypass mode)",
                "data": {"entities": [], "relationships": [], "chunks": [], "references": [], "communities": [], "concepts": []},
                "metadata": {"query_mode": mode, "keywords": {"high_level": [], "low_level": []}}
            }

        if self.config.auto_decompose and p.subqueries is None:
            p.subqueries = await self._decompose_question(question)

        if not p.hl_keywords and not p.ll_keywords:
            kw_res = await self.extractor.extract_keywords(question)
            p.hl_keywords = kw_res.high_level_keywords
            p.ll_keywords = kw_res.low_level_keywords

        query_vec = await self.llm.get_embedding(question)

        # Low-level keywords name concrete entities, so they sharpen entity search.
        # High-level keywords describe themes, so they steer relation ranking.
        entity_vec = query_vec
        if p.ll_keywords:
            entity_vec = await self.llm.get_embedding(
                f"{question}\nEntities: {', '.join(p.ll_keywords)}"
            )

        similar_entities: List[Tuple[Vertex, float]] = []
        similar_docs: List[Tuple[Vertex, float]] = []
        graph_triples: List[Dict[str, Any]] = []
        relation_seeded: List[Dict[str, Any]] = []
        relation_lexical: List[Dict[str, Any]] = []
        node_distances: Dict[str, int] = {}

        # Parse belief-time cutoff once. When None (including when
        # as_believed_at is omitted), every entity and document retrieval path
        # below takes the exact existing fast path with zero extra queries.
        believed_cutoff = _parse_instant(p.as_believed_at) if p.as_believed_at else None
        entity_belief_cache: Dict[str, Optional[Any]] = {}

        if mode in ENTITY_MODES:
            if believed_cutoff is not None:
                ent_fetch_k = min(max(p.top_k * 4, 20), 200)
                raw_entities = await self.store.search_similar_entities(
                    entity_vec, top_k=ent_fetch_k, space=target_space
                )
                gated_entities = await self._filter_entities_as_believed_at(
                    raw_entities,
                    believed_cutoff,
                    space=target_space,
                    cache=entity_belief_cache,
                )
                similar_entities = gated_entities[: p.top_k]
            else:
                similar_entities = await self.store.search_similar_entities(
                    entity_vec, top_k=p.top_k, space=target_space
                )
            if p.subqueries:
                # Each subquery seeds its own entity search; the walks then run
                # from the union. A question comparing two events embeds as one
                # vector resembling neither, so the second event's entities sit
                # below the cutoff however large top_k is. Deduplicated by vertex
                # id keeping the better score.
                seen = {v.id: (v, d) for v, d in similar_entities}
                per_sub = max(4, p.top_k // max(1, len(p.subqueries)))
                sub_fetch_k = (
                    min(max(per_sub * 4, 16), 100)
                    if believed_cutoff is not None
                    else per_sub
                )
                for sub in p.subqueries:
                    sub_vec = await self.llm.get_embedding(sub)
                    sub_hits = await self.store.search_similar_entities(
                        sub_vec, top_k=sub_fetch_k, space=target_space
                    )
                    if believed_cutoff is not None:
                        sub_hits = (
                            await self._filter_entities_as_believed_at(
                                sub_hits,
                                believed_cutoff,
                                space=target_space,
                                cache=entity_belief_cache,
                            )
                        )[:per_sub]
                    for v, dist in sub_hits:
                        if v.id not in seen or dist < seen[v.id][1]:
                            seen[v.id] = (v, dist)
                similar_entities = list(seen.values())
        if mode in DOCUMENT_MODES:
            if believed_cutoff is not None:
                doc_fetch_k = min(max(p.top_k * 4, 20), 200)
                raw_docs = await self.store.search_similar_documents(
                    query_vec, top_k=doc_fetch_k, space=target_space
                )
                similar_docs = [
                    (v, d) for v, d in raw_docs if _created_at_or_before(v, believed_cutoff)
                ][: p.top_k]
            else:
                similar_docs = await self.store.search_similar_documents(
                    query_vec, top_k=p.top_k, space=target_space
                )

        if mode in ENTITY_MODES:
            max_hops = p.max_hops if p.max_hops is not None else self.config.max_hops
            include_superseded = (
                p.include_superseded if p.include_superseded is not None
                else self.config.include_superseded
            )
            # When temporal point-in-time axes are active, admit superseded
            # edges during traversal so _filter_temporal can evaluate whether
            # an edge was believed active at as_believed_at or carried an
            # explicit [valid_from..valid_to] interval covering as_of.
            walk_include_superseded = bool(
                include_superseded or p.as_believed_at or p.as_of
            )
            walk_as_of = None if (p.as_of or p.as_believed_at) else p.as_of
            # Hop count per vertex, accumulated from the walk. The channels that
            # do not walk have no distance of their own, and this is the only
            # place a real one is known.
            node_distances.update({v.id: 0 for v, _ in similar_entities})
            for entity_vertex, _dist in similar_entities:
                for edge, source, target, hops in await self.store.get_neighborhood(
                    entity_vertex.id,
                    max_hops=max_hops,
                    space=target_space,
                    as_of=walk_as_of,
                    include_superseded=walk_include_superseded,
                    max_edges=self.config.max_relation_edges,
                    direction=direction,
                ):
                    graph_triples.append(self._format_triple(edge, source, target, hops))
                    for endpoint in (source, target):
                        if hops < node_distances.get(endpoint.id, 1 << 30):
                            node_distances[endpoint.id] = hops

            # Second channel: relations found by searching their own embeddings.
            # Traversal can only rank what it reached, so a question describing a
            # relationship whose endpoints are generically named never surfaces
            # the right edges however well the candidates are ordered. This
            # searches every relation instead of walking to it.
            if self.config.embed_relations and (
                    self.config.merge_strategy == "rrf"
                    or self.config.relation_seed_quota > 0):
                seeded = []
                for edge, _dist in await self.store.search_similar_relations(
                    query_vec, top_k=self.config.max_relation_edges, space=target_space
                ):
                    src, tgt = await self.store.get_relation_endpoints(edge)
                    if src is not None and tgt is not None:
                        seeded.append(self._format_triple(edge, src, tgt, hops=1))
                relation_seeded = seeded

            # Third channel: lexical retrieval. Embeddings place rare
            # identifiers badly — a part number or a designation like 737-9
            # carries the question's meaning and sits nowhere useful in vector
            # space — and those are frequently the term a question turns on.
            if self.config.lexical_search:
                # Subqueries search the lexical channel too: BM25 is where a
                # distinctively-worded second event is most likely to surface.
                lex_queries = [question] + list(p.subqueries or [])
                lex_k = max(8, self.config.lexical_top_k // len(lex_queries))
                for lex_q in lex_queries:
                    for edge, _rank in await self.store.search_relations_text(
                            lex_q, top_k=lex_k, space=target_space):
                        src, tgt = await self.store.get_relation_endpoints(edge)
                        if src is not None and tgt is not None:
                            relation_lexical.append(self._format_triple(edge, src, tgt, hops=1))

            # Pull in passages that mention the matched entities. A question can
            # match an entity by name while the passage explaining it uses none
            # of the query's wording, including passages in other documents.
            if self.config.expand_chunks_via_mentions and similar_entities and mode in DOCUMENT_MODES:
                have = [v.id for v, _ in similar_docs]
                mention_limit = (
                    min(max(p.top_k * 4, 20), 200)
                    if believed_cutoff is not None
                    else p.top_k
                )
                extra = await self.store.find_chunks_mentioning(
                    [v.id for v, _ in similar_entities],
                    limit=mention_limit,
                    space=target_space,
                    exclude_ids=have,
                )
                if believed_cutoff is not None:
                    extra = [
                        v for v in extra if _created_at_or_before(v, believed_cutoff)
                    ][: p.top_k]
                similar_docs.extend((v, 1.0) for v in extra)

        communities: List[Dict[str, Any]] = []
        if mode in GLOBAL_MODES:
            communities = await self._retrieve_communities(query_vec, p, target_space)
            # Relations remain useful alongside reports, but when communities
            # exist they carry the corpus-level answer and relations are support.
            graph_triples.extend(await self._global_relations(p, query_vec, target_space))

        use_concepts = p.use_concepts if p.use_concepts is not None else self.config.use_concepts
        concepts_data: List[Dict[str, Any]] = []
        concept_triples: List[Dict[str, Any]] = []
        if use_concepts:
            concepts_data, concept_triples, bridged_entities = await self._retrieve_concepts(
                question=question,
                query_vec=query_vec,
                p=p,
                target_space=target_space,
                matched_entity_ids=[str(v.id) for v, _ in similar_entities],
                direction=direction,
                believed_cutoff=believed_cutoff,
                entity_belief_cache=entity_belief_cache,
            )
            if bridged_entities:
                have_eids = {str(v.id) for v, _ in similar_entities}
                for bv in bridged_entities:
                    if str(bv.id) not in have_eids:
                        have_eids.add(str(bv.id))
                        similar_entities.append((bv, 0.5))
                        node_distances.setdefault(bv.id, 1)

        # Each channel is filtered and ordered on its own terms: traversal by
        # hop distance, relation search by similarity, lexical by ts_rank, and
        # concept-bridged evidence by semantic match, then combined.
        traversed = self._filter_temporal(self._dedupe_triples(graph_triples), p)
        seeded = self._filter_temporal(relation_seeded, p, sort=False)
        lexical = self._filter_temporal(relation_lexical, p, sort=False)
        concept_filtered = (
            self._filter_temporal(self._dedupe_triples(concept_triples), p, sort=False)
            if concept_triples else []
        )

        if self.config.merge_strategy == "rrf":
            # Fusion, not a fixed share: a relation several channels agree on
            # outranks one a single channel ranked first. A quota cannot admit
            # a third channel without re-tuning its constant, and appending one
            # to an existing list buries it behind entries the token budget
            # truncates.
            graph_triples = self._dedupe_triples(
                self._merge_by_rrf(
                    [c for c in (traversed, seeded, lexical, concept_filtered) if c]
                )
            )
        else:
            # The earlier fixed-share interleave. Kept because every measurement
            # in evaluation/README.md before RRF was taken against it, and it
            # ignores the lexical channel by construction.
            merged_base = self._merge_by_quota(
                traversed, seeded, self.config.relation_seed_quota
            )
            graph_triples = self._dedupe_triples(merged_base + concept_filtered)

        # Reranking runs after the merge and before truncation, which is the
        # only point where every channel's candidates sit in one order and none
        # has been discarded yet. Distance first, then MMR: distance is a
        # statement about relevance, and MMR is defined as a trade against
        # whatever relevance order it is handed.
        if self.config.node_distance_rerank:
            graph_triples = self._rerank_by_node_distance(graph_triples, node_distances)
        if self.config.mmr_enabled:
            graph_triples = self._apply_mmr(graph_triples, self.config.mmr_lambda)

        # Opt-in signal-aware retrieval reranking, filtering, and context annotations.
        # Completely bypassed (zero extra queries) unless enabled in config or QueryParam.
        signal_rerank_active = bool(
            p.signal_channel
            or p.min_signal is not None
            or self.config.use_signals_in_retrieval
        )
        include_sig_ctx = (
            p.include_signals_in_context
            if p.include_signals_in_context is not None
            else self.config.include_signals_in_context
        )
        ent_sig_map: Dict[str, Dict[str, Any]] = {}
        rel_sig_map: Dict[str, Dict[str, Any]] = {}
        con_sig_map: Dict[str, Dict[str, Any]] = {}
        doc_sig_map: Dict[str, Dict[str, Any]] = {}
        sig_now = datetime.now(timezone.utc)

        if signal_rerank_active or include_sig_ctx:
            ent_ids = [str(v.id) for v, _ in similar_entities]
            for tr in graph_triples:
                if tr.get("src_key") is not None:
                    ent_ids.append(str(tr["src_key"]))
                if tr.get("tgt_key") is not None:
                    ent_ids.append(str(tr["tgt_key"]))
            rel_ids = [str(tr["edge_id"]) for tr in graph_triples if tr.get("edge_id") is not None]
            con_ids = [
                str(c["concept_id"]) for c in concepts_data if c.get("concept_id") is not None
            ]
            doc_ids = [str(v.id) for v, _ in similar_docs]
            ent_sig_map = await self.store.get_signals_by_ids("entities", ent_ids)
            rel_sig_map = await self.store.get_signals_by_ids("relations", rel_ids, is_edge=True)
            con_sig_map = await self.store.get_signals_by_ids("concepts", con_ids)
            doc_sig_map = await self.store.get_signals_by_ids("documents", doc_ids)

        if signal_rerank_active:
            sig_channel = p.signal_channel or self.config.retrieval_signal_channel
            sig_weight = (
                p.signal_weight
                if p.signal_weight is not None
                else self.config.retrieval_signal_weight
            )
            sig_min = (
                p.min_signal if p.min_signal is not None else self.config.retrieval_min_signal
            )

            def _ch_val(raw_sig: Optional[Dict[str, Any]]) -> float:
                if not raw_sig or sig_channel not in raw_sig:
                    return 0.0
                return evaluate_signal_channel(raw_sig, sig_channel, now=sig_now).value

            if similar_entities:
                scored_entities = []
                for idx, (v, dist) in enumerate(similar_entities):
                    sv = _ch_val(ent_sig_map.get(str(v.id)))
                    if sig_min is not None and sv < sig_min:
                        continue
                    base = max(1e-6, 1.0 - float(dist)) if dist is not None else 1e-6
                    scored_entities.append((modulate_score(base, sv, sig_weight), -idx, v, dist))
                scored_entities.sort(key=lambda item: (item[0], item[1]), reverse=True)
                similar_entities = [(v, dist) for _, _, v, dist in scored_entities]

            if graph_triples:
                scored_triples = []
                for idx, tr in enumerate(graph_triples):
                    eid = str(tr["edge_id"]) if tr.get("edge_id") is not None else ""
                    edge_raw = rel_sig_map.get(eid)
                    if edge_raw and sig_channel in edge_raw:
                        sv = _ch_val(edge_raw)
                    else:
                        # Fall back to mean endpoint entity signal when edge has none.
                        ep_vals = []
                        for k in ("src_key", "tgt_key"):
                            if tr.get(k) is not None:
                                eraw = ent_sig_map.get(str(tr[k]))
                                if eraw and sig_channel in eraw:
                                    ep_vals.append(_ch_val(eraw))
                        sv = sum(ep_vals) / len(ep_vals) if ep_vals else 0.0
                    if sig_min is not None and sv < sig_min:
                        continue
                    base = 1.0 / (1.0 + idx)
                    scored_triples.append((modulate_score(base, sv, sig_weight), -idx, tr))
                scored_triples.sort(key=lambda item: (item[0], item[1]), reverse=True)
                graph_triples = [tr for _, _, tr in scored_triples]

            if concepts_data:
                scored_concepts = []
                for idx, c in enumerate(concepts_data):
                    cid = str(c["concept_id"]) if c.get("concept_id") is not None else ""
                    sv = _ch_val(con_sig_map.get(cid))
                    if sig_min is not None and sv < sig_min:
                        continue
                    base = 1.0 / (1.0 + idx)
                    scored_concepts.append((modulate_score(base, sv, sig_weight), -idx, c))
                scored_concepts.sort(key=lambda item: (item[0], item[1]), reverse=True)
                concepts_data = [c for _, _, c in scored_concepts]

            if similar_docs:
                scored_docs = []
                for idx, (v, dist) in enumerate(similar_docs):
                    sv = _ch_val(doc_sig_map.get(str(v.id)))
                    if sig_min is not None and sv < sig_min:
                        continue
                    base = 1.0 / (1.0 + idx)
                    scored_docs.append((modulate_score(base, sv, sig_weight), -idx, v, dist))
                scored_docs.sort(key=lambda item: (item[0], item[1]), reverse=True)
                similar_docs = [(v, dist) for _, _, v, dist in scored_docs]

        # Opt-in Predicted vs. Actual Value retrieval reranking, filtering, and context tags.
        # Completely bypassed (zero extra queries) unless enabled in config or QueryParam.
        value_rerank_active = bool(
            (p.use_value_ranking is True)
            or (p.use_value_ranking is None and self.config.use_value_in_retrieval)
            or (p.min_value is not None)
        )
        include_val_ctx = (
            p.include_value_in_context
            if p.include_value_in_context is not None
            else self.config.include_value_in_context
        )
        use_decision_effective = (
            bool(p.use_decision_policy)
            if p.use_decision_policy is not None
            else bool(self.config.use_decision_policy)
        )
        ent_val_map: Dict[str, ValuePrediction] = {}
        rel_val_map: Dict[str, ValuePrediction] = {}
        con_val_map: Dict[str, ValuePrediction] = {}
        doc_val_map: Dict[str, ValuePrediction] = {}

        if value_rerank_active or include_val_ctx or (
            use_decision_effective and self.config.enable_value_learning
        ):
            val_ctx = p.value_context or (p.decision_domain if use_decision_effective else None)
            val_space = p.space if p.space is not None else self.config.space
            v_ent_ids = [str(v.id) for v, _ in similar_entities]
            for tr in graph_triples:
                if tr.get("src_key") is not None:
                    v_ent_ids.append(str(tr["src_key"]))
                if tr.get("tgt_key") is not None:
                    v_ent_ids.append(str(tr["tgt_key"]))
            v_rel_ids = [
                str(tr["edge_id"]) for tr in graph_triples if tr.get("edge_id") is not None
            ]
            ent_val_map = await self.store.predict_values_for_ids(
                "entity", v_ent_ids, context=val_ctx, space=val_space, now=sig_now
            )
            rel_val_map = await self.store.predict_values_for_ids(
                "relation", v_rel_ids, context=val_ctx, space=val_space, now=sig_now
            )
            if value_rerank_active or include_val_ctx:
                v_con_ids = [
                    str(c["concept_id"]) for c in concepts_data if c.get("concept_id") is not None
                ]
                v_doc_ids = [str(v.id) for v, _ in similar_docs]
                con_val_map = await self.store.predict_values_for_ids(
                    "concept", v_con_ids, context=val_ctx, space=val_space, now=sig_now
                )
                doc_val_map = await self.store.predict_values_for_ids(
                    "document", v_doc_ids, context=val_ctx, space=val_space, now=sig_now
                )

        if value_rerank_active:
            val_weight = (
                p.value_weight
                if p.value_weight is not None
                else self.config.retrieval_value_weight
            )
            val_min = (
                p.min_value if p.min_value is not None else self.config.retrieval_min_value
            )

            if similar_entities:
                scored_entities = []
                for idx, (v, dist) in enumerate(similar_entities):
                    vp = ent_val_map.get(str(v.id))
                    vv = vp.effective_value if vp is not None else 0.0
                    if val_min is not None and vv < val_min:
                        continue
                    base = max(1e-6, 1.0 - float(dist)) if dist is not None else 1e-6
                    scored_entities.append((modulate_score(base, vv, val_weight), -idx, v, dist))
                scored_entities.sort(key=lambda item: (item[0], item[1]), reverse=True)
                similar_entities = [(v, dist) for _, _, v, dist in scored_entities]

            if graph_triples:
                scored_triples = []
                for idx, tr in enumerate(graph_triples):
                    eid = str(tr["edge_id"]) if tr.get("edge_id") is not None else ""
                    rp = rel_val_map.get(eid)
                    if rp is not None and (rp.realized_value is not None or rp.effective_value != 0.0):
                        vv = rp.effective_value
                    else:
                        ep_vals = []
                        for k in ("src_key", "tgt_key"):
                            if tr.get(k) is not None:
                                ep = ent_val_map.get(str(tr[k]))
                                if ep is not None:
                                    ep_vals.append(ep.effective_value)
                        vv = sum(ep_vals) / len(ep_vals) if ep_vals else 0.0
                    if val_min is not None and vv < val_min:
                        continue
                    base = 1.0 / (1.0 + idx)
                    scored_triples.append((modulate_score(base, vv, val_weight), -idx, tr))
                scored_triples.sort(key=lambda item: (item[0], item[1]), reverse=True)
                graph_triples = [tr for _, _, tr in scored_triples]

            if concepts_data:
                scored_concepts = []
                for idx, c in enumerate(concepts_data):
                    cid = str(c["concept_id"]) if c.get("concept_id") is not None else ""
                    cp = con_val_map.get(cid)
                    vv = cp.effective_value if cp is not None else 0.0
                    if val_min is not None and vv < val_min:
                        continue
                    base = 1.0 / (1.0 + idx)
                    scored_concepts.append((modulate_score(base, vv, val_weight), -idx, c))
                scored_concepts.sort(key=lambda item: (item[0], item[1]), reverse=True)
                concepts_data = [c for _, _, c in scored_concepts]

            if similar_docs:
                scored_docs = []
                for idx, (v, dist) in enumerate(similar_docs):
                    dp = doc_val_map.get(str(v.id))
                    vv = dp.effective_value if dp is not None else 0.0
                    if val_min is not None and vv < val_min:
                        continue
                    base = 1.0 / (1.0 + idx)
                    scored_docs.append((modulate_score(base, vv, val_weight), -idx, v, dist))
                scored_docs.sort(key=lambda item: (item[0], item[1]), reverse=True)
                similar_docs = [(v, dist) for _, _, v, dist in scored_docs]

        if believed_cutoff is not None:
            # Belief time governs both the document and entity channels.
            # Filtering only relations left post-watermark text and post-cutoff
            # entities in the answer, breaking point-in-time audit guarantees.
            similar_docs = [
                (v, d) for v, d in similar_docs
                if _created_at_or_before(v, believed_cutoff)
            ]
            # Sync reconstructed historical names onto surviving triples when an
            # endpoint vertex was renamed after cutoff.
            if entity_belief_cache and graph_triples:
                for tr in graph_triples:
                    src_v = entity_belief_cache.get(str(tr.get("src_key") or ""))
                    if src_v is not None:
                        hist_src = (src_v.payload or {}).get("name")
                        if hist_src:
                            tr["src_id"] = hist_src
                    tgt_v = entity_belief_cache.get(str(tr.get("tgt_key") or ""))
                    if tgt_v is not None:
                        hist_tgt = (tgt_v.payload or {}).get("name")
                        if hist_tgt:
                            tr["tgt_id"] = hist_tgt

        include_prov = (
            p.include_provenance
            if p.include_provenance is not None
            else self.config.include_provenance
        )
        ent_prov_map: Dict[str, List[str]] = {}
        rel_prov_map: Dict[str, List[str]] = {}
        if include_prov:
            if similar_entities:
                ent_prov_map = await self.store.get_entity_source_doc_keys(
                    [str(v.id) for v, _ in similar_entities],
                    space=target_space,
                )
            rel_edge_ids = [
                str(tr["edge_id"]) for tr in graph_triples if tr.get("edge_id") is not None
            ]
            if rel_edge_ids:
                rel_prov_map = await self.store.get_relation_source_doc_keys(
                    rel_edge_ids,
                    space=target_space,
                )

        formatted_entities = []
        for v, _dist in similar_entities:
            dist_val = float(_dist) if _dist is not None else None
            item: Dict[str, Any] = {
                "entity_name": v.payload.get("name"),
                "entity_type": v.payload.get("type"),
                "description": v.payload.get("description"),
                "distance": dist_val,
                "similarity": float(1.0 - dist_val) if dist_val is not None else None,
            }
            if include_prov:
                item["source_doc_keys"] = ent_prov_map.get(str(v.id), [])
            if include_sig_ctx:
                sm = evaluate_signal_map(ent_sig_map.get(str(v.id)), now=sig_now)
                if sm:
                    item["signals"] = sm
            if include_val_ctx:
                vp = ent_val_map.get(str(v.id))
                if vp is not None:
                    item["value"] = vp.to_summary_dict()
            formatted_entities.append(item)

        if include_prov:
            for tr in graph_triples:
                eid = str(tr["edge_id"]) if tr.get("edge_id") is not None else ""
                tr["source_doc_keys"] = rel_prov_map.get(eid, [])

        if include_sig_ctx:
            for tr in graph_triples:
                eid = str(tr["edge_id"]) if tr.get("edge_id") is not None else ""
                sm = evaluate_signal_map(rel_sig_map.get(eid), now=sig_now)
                if sm:
                    tr["signals"] = sm
            for c in concepts_data:
                cid = str(c["concept_id"]) if c.get("concept_id") is not None else ""
                sm = evaluate_signal_map(con_sig_map.get(cid), now=sig_now)
                if sm:
                    c["signals"] = sm

        if include_val_ctx:
            for tr in graph_triples:
                eid = str(tr["edge_id"]) if tr.get("edge_id") is not None else ""
                rp = rel_val_map.get(eid)
                if rp is not None:
                    tr["value"] = rp.to_summary_dict()
            for c in concepts_data:
                cid = str(c["concept_id"]) if c.get("concept_id") is not None else ""
                cp = con_val_map.get(cid)
                if cp is not None:
                    c["value"] = cp.to_summary_dict()
        # Opt-in lazy query-time subgraph Belief Propagation.
        # Completely bypassed (zero extra queries, identical output) unless opted in.
        use_pgm_effective = (
            bool(p.use_pgm)
            if p.use_pgm is not None
            else bool(
                (self.config.enable_pgm and self.config.use_pgm_in_retrieval)
                or (use_decision_effective and self.config.enable_pgm)
                or p.min_posterior_prob is not None
                or p.pgm_evidence
            )
        )
        pgm_meta: Optional[Dict[str, Any]] = None
        if use_pgm_effective:
            pgm_meta = await self._apply_query_time_pgm(
                graph_triples,
                p=p,
                target_space=target_space,
                now=sig_now,
            )

        # Opt-in Bayesian Decision Policy annotations over retrieved entities and triples.
        # Completely bypassed (zero extra queries, identical output) when disabled.
        decision_meta: Optional[Dict[str, Any]] = None
        if use_decision_effective:
            dec_domain = p.decision_domain or p.value_context
            if p.decision_stakes is not None:
                dec_stakes = str(p.decision_stakes).strip().lower()
                if dec_stakes not in VALID_DOMAIN_STAKES:
                    raise ValueError(
                        f"Invalid decision_stakes {p.decision_stakes!r}. "
                        f"Expected one of {sorted(VALID_DOMAIN_STAKES)}."
                    )
            else:
                dec_stakes = self.store._resolve_configured_domain_stakes(dec_domain) or "low"
                if (
                    dec_stakes == "low"
                    and dec_domain is not None
                    and self.config.enable_domain_transfer
                ):
                    dtg_dec = await self.store.build_domain_transfer_graph(space=target_space)
                    dec_stakes = dtg_dec.get_stakes(dec_domain)

            action_counts: Dict[str, int] = {"ACT": 0, "VERIFY": 0, "ABSTAIN": 0}
            ent_incident_beliefs: Dict[str, List[Tuple[float, float, float]]] = {}

            for tr in graph_triples:
                eid = str(tr["edge_id"]) if tr.get("edge_id") is not None else ""
                p_true = float(tr["posterior_prob"]) if tr.get("posterior_prob") is not None else 1.0
                ent_bits = float(tr.get("entropy_bits") or 0.0)
                conf = float(tr.get("conflict_score") or 0.0)
                for key_col in ("src_key", "tgt_key"):
                    if tr.get(key_col) is not None and tr.get("posterior_prob") is not None:
                        ent_incident_beliefs.setdefault(str(tr[key_col]), []).append(
                            (p_true, ent_bits, conf)
                        )

                rp = rel_val_map.get(eid) if eid else None
                has_rel_val = rp is not None and (
                    rp.observation_count > 0
                    or rp.realized_value is not None
                    or abs(rp.effective_value) > 1e-9
                )
                if has_rel_val and rp is not None:
                    v_pred = float(rp.effective_value)
                    v_unc = float(rp.uncertainty)
                elif use_pgm_effective or tr.get("posterior_prob") is not None:
                    v_pred = 1.0
                    v_unc = 0.0
                elif rp is not None:
                    v_pred = float(rp.effective_value)
                    v_unc = float(rp.uncertainty)
                else:
                    v_pred = 1.0
                    v_unc = 0.0

                hs_unv = bool(rp.high_stakes_unverified) if rp is not None else False
                rel_lbl = f"{tr.get('src_id', '')} --[{tr.get('relation_type', '')}]--> {tr.get('tgt_id', '')}"
                verdict = evaluate_decision(
                    DecisionInput(
                        item_id=f"relation:{eid or rel_lbl}",
                        label=rel_lbl,
                        domain=dec_domain,
                        stakes=dec_stakes,
                        posterior_prob=max(0.0, min(1.0, p_true)),
                        entropy_bits=max(0.0, ent_bits),
                        conflict_score=max(0.0, min(1.0, conf)),
                        predicted_value=max(-1.0, min(1.0, v_pred)),
                        value_uncertainty=max(0.0, v_unc),
                        high_stakes_unverified=hs_unv,
                    )
                )
                tr["decision"] = verdict.to_dict()
                action_counts[verdict.action] = action_counts.get(verdict.action, 0) + 1

            for (v, _dist), item in zip(similar_entities, formatted_entities):
                vid_str = str(v.id)
                inc = ent_incident_beliefs.get(vid_str)
                if inc:
                    p_true = sum(x[0] for x in inc) / len(inc)
                    ent_bits = max(x[1] for x in inc)
                    conf = max(x[2] for x in inc)
                else:
                    p_true, ent_bits, conf = 1.0, 0.0, 0.0
                vp = ent_val_map.get(vid_str)
                if vp is not None:
                    v_pred = float(vp.effective_value)
                    v_unc = float(vp.uncertainty)
                    hs_unv = bool(vp.high_stakes_unverified)
                elif inc:
                    v_pred = 1.0
                    v_unc = 0.0
                    hs_unv = False
                else:
                    v_pred = 0.0
                    v_unc = 0.0
                    hs_unv = False
                verdict = evaluate_decision(
                    DecisionInput(
                        item_id=f"entity:{vid_str}",
                        label=str(item.get("entity_name") or vid_str),
                        domain=dec_domain,
                        stakes=dec_stakes,
                        posterior_prob=max(0.0, min(1.0, p_true)),
                        entropy_bits=max(0.0, ent_bits),
                        conflict_score=max(0.0, min(1.0, conf)),
                        predicted_value=max(-1.0, min(1.0, v_pred)),
                        value_uncertainty=max(0.0, v_unc),
                        high_stakes_unverified=hs_unv,
                    )
                )
                item["decision"] = verdict.to_dict()
                action_counts[verdict.action] = action_counts.get(verdict.action, 0) + 1

            decision_meta = {
                "enabled": True,
                "domain": dec_domain,
                "stakes": dec_stakes,
                "action_counts": action_counts,
            }

        formatted_chunks = []
        for v, _dist in similar_docs:
            dist_val = float(_dist) if _dist is not None else None
            chunk_item: Dict[str, Any] = {
                "chunk_id": v.id,
                "content": v.payload.get("text"),
                "metadata": DocumentMetadata.from_dict(v.payload).to_dict(),
                "distance": dist_val,
                "similarity": float(1.0 - dist_val) if dist_val is not None else None,
            }
            if include_sig_ctx:
                sm = evaluate_signal_map(doc_sig_map.get(str(v.id)), now=sig_now)
                if sm:
                    chunk_item["signals"] = sm
            if include_val_ctx:
                dp = doc_val_map.get(str(v.id))
                if dp is not None:
                    chunk_item["value"] = dp.to_summary_dict()
            formatted_chunks.append(chunk_item)

        references = [{
            "reference_id": f"[{idx + 1}]",
            "document": v.payload.get("document") or f"Doc Chunk {v.id}"
        } for idx, (v, _dist) in enumerate(similar_docs)]

        if (
            self.config.enable_signals
            and self.config.auto_reinforce_salience
            and similar_entities
        ):
            for v, _ in similar_entities[: p.top_k]:
                try:
                    await self.store.emit_entity_signal(
                        str(v.id),
                        "salience",
                        self.config.auto_reinforce_salience_delta,
                        propagate=False,
                        space=p.space,
                        now=sig_now,
                    )
                except Exception as exc:
                    logger.debug("auto_reinforce_salience skipped for entity %s: %s", v.id, exc)

        if self.config.record_retrieval_events:
            await self.store.record_retrieval_event(
                mode=mode, query_text=question,
                entity_ids=[v.id for v, _d in similar_entities],
                community_ids=[str(c.get("community_id")) for c in communities
                               if c.get("community_id") is not None],
                space=p.space)

        metadata_out: Dict[str, Any] = {
            "query_mode": mode,
            "keywords": {
                "high_level": p.hl_keywords,
                "low_level": p.ll_keywords
            },
            "processing_info": {
                "total_entities_found": len(similar_entities),
                "total_relations_found": len(graph_triples),
                "final_chunks_count": len(similar_docs),
                "communities_found": len(communities),
                "concepts_found": len(concepts_data),
            }
        }
        if pgm_meta is not None:
            metadata_out["pgm"] = pgm_meta
        if decision_meta is not None:
            metadata_out["decision_policy"] = decision_meta

        return {
            "status": "success",
            "message": "Query data retrieved successfully",
            "data": {
                "entities": formatted_entities,
                "relationships": graph_triples,
                "chunks": formatted_chunks,
                "references": references,
                "communities": communities,
                "concepts": concepts_data,
            },
            "metadata": metadata_out,
        }

    async def _retrieve_concepts(
        self,
        *,
        question: str,
        query_vec: List[float],
        p: QueryParam,
        target_space: str,
        matched_entity_ids: Sequence[str],
        direction: str,
        believed_cutoff: Optional[datetime] = None,
        entity_belief_cache: Optional[Dict[str, Optional[Any]]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Vertex]]:
        """Retrieve matching Concepts, bridge down to grounded evidence, and enforce temporal safety."""
        is_temporal = bool(p.as_of or p.as_believed_at)
        max_depth = (
            p.concept_max_depth
            if p.concept_max_depth is not None
            else self.config.concept_max_depth
        )
        include_superseded = (
            p.include_superseded
            if p.include_superseded is not None
            else self.config.include_superseded
        )
        walk_include_superseded = bool(include_superseded or is_temporal)

        concept_vec = query_vec
        if p.hl_keywords:
            concept_vec = await self.llm.get_embedding(
                f"{question}\nThemes: {', '.join(p.hl_keywords)}"
            )

        matched_by_id: Dict[str, Tuple[Vertex, float, str]] = {}
        try:
            vec_hits = await self.store.search_similar_concepts(
                concept_vec, top_k=p.top_k, space=target_space, include_dormant=False
            )
            for v, dist in vec_hits:
                matched_by_id[str(v.id)] = (v, float(dist), "vector")
        except Exception as e:
            logger.warning("Concept vector search failed (%s); continuing without concepts.", e)
            return [], [], []

        lex_terms = [question] + list(p.hl_keywords or []) + list(p.ll_keywords or [])
        for lv in await self.store.search_concepts_lexical(
            lex_terms, top_k=p.top_k, space=target_space, include_dormant=False
        ):
            lvid = str(lv.id)
            if lvid not in matched_by_id:
                matched_by_id[lvid] = (lv, 0.25, "lexical")

        # 1-hop upward context from concrete entities matched by the query.
        if matched_entity_ids:
            ent_links = await self.store.get_concepts_for_entities(
                matched_entity_ids, space=target_space
            )
            direct_cids = {
                item["concept_id"]
                for links in ent_links.values()
                for item in links
            }
            if direct_cids:
                ancestors_map = await self.store.get_concept_ancestors(
                    sorted(direct_cids), max_depth=1, space=target_space
                )
                upward_cids = set(direct_cids)
                for ancs in ancestors_map.values():
                    upward_cids.update(ancs)
                for ucid in sorted(upward_cids):
                    if ucid not in matched_by_id:
                        uv = await self.store.get_concept_by_id(ucid, include_dormant=False)
                        if uv is not None:
                            matched_by_id[ucid] = (uv, 0.45, "upward")

        if not matched_by_id:
            return [], [], []

        ordered_seeds = sorted(
            matched_by_id.items(),
            key=lambda kv: (kv[1][1], str((kv[1][0].payload or {}).get("name") or "")),
        )[: max(p.top_k, 1)]
        seed_ids = [cid for cid, _ in ordered_seeds]

        descendants_map = await self.store.get_concept_descendants(
            seed_ids, max_depth=max_depth, space=target_space
        )
        all_concepts_map = {
            str(cv.id): self.store.vertex_to_concept(cv)
            for cv in await self.store.list_concepts(space=target_space, include_dormant=False)
        }
        assoc_edges = await self.store.get_concept_association_edges(space=target_space)
        hier_edges = await self.store.get_concept_hierarchy_edges(space=target_space)

        parents_by_cid: Dict[str, List[str]] = {}
        for he in hier_edges:
            fid, tid = str(he.from_id), str(he.to_id)
            if tid in all_concepts_map:
                parents_by_cid.setdefault(fid, []).append(all_concepts_map[tid].name)

        assocs_by_cid: Dict[str, List[Dict[str, Any]]] = {}
        for ae in assoc_edges:
            fid, tid = str(ae.from_id), str(ae.to_id)
            ap = ae.payload or {}
            if fid in all_concepts_map and tid in all_concepts_map:
                assocs_by_cid.setdefault(fid, []).append({
                    "target_id": tid,
                    "target_name": all_concepts_map[tid].name,
                    "relation_type": ae.relation_type,
                    "direction": "out",
                    "rationale": str(ap.get("rationale") or ""),
                })
                assocs_by_cid.setdefault(tid, []).append({
                    "target_id": fid,
                    "target_name": all_concepts_map[fid].name,
                    "relation_type": ae.relation_type,
                    "direction": "in",
                    "rationale": str(ap.get("rationale") or ""),
                })

        # Walk down from each seed concept to grounded entities & relations.
        traverse_cids: List[str] = []
        seen_cids: Set[str] = set()
        for sid in seed_ids:
            for cid in [sid] + list(descendants_map.get(sid, [])):
                if cid not in seen_cids and cid in all_concepts_map:
                    seen_cids.add(cid)
                    traverse_cids.append(cid)

        bridged_entity_ids: Set[str] = set()
        concept_triples: List[Dict[str, Any]] = []
        for cid in traverse_cids:
            grounding = await self.store.get_concept_grounding(
                cid,
                space=target_space,
                include_dormant=False,
                include_superseded=walk_include_superseded,
            )
            for ent in grounding["entities"]:
                bridged_entity_ids.add(str(ent["id"]))
            for rel in grounding["relations"]:
                concept_triples.append(
                    self._format_triple(rel["edge"], rel["from_vertex"], rel["to_vertex"], hops=1)
                )

        bridged_entities: List[Vertex] = []
        if bridged_entity_ids:
            bridged_entities = await self.store.client.get_vertices_by_ids(
                "entities",
                realm=self.store.realm,
                vertex_ids=sorted(bridged_entity_ids),
                include_embedding=False,
            )
            data_space = self.store.resolve_concept_data_space(target_space)
            if believed_cutoff is not None and bridged_entities:
                gated_bridged = await self._filter_entities_as_believed_at(
                    [(bv, 0.5) for bv in bridged_entities],
                    believed_cutoff,
                    space=data_space,
                    cache=entity_belief_cache,
                )
                bridged_entities = [bv for bv, _ in gated_bridged]
            walk_as_of = None if is_temporal else p.as_of
            for bv in bridged_entities:
                for edge, source, target, hops in await self.store.get_neighborhood(
                    bv.id,
                    max_hops=1,
                    space=data_space,
                    as_of=walk_as_of,
                    include_superseded=walk_include_superseded,
                    max_edges=max(10, self.config.max_relation_edges // 2),
                    direction=direction,
                ):
                    concept_triples.append(self._format_triple(edge, source, target, hops=hops + 1))

        formatted_concepts: List[Dict[str, Any]] = []
        for sid, (v, dist, source_kind) in ordered_seeds:
            c = self.store.vertex_to_concept(v)
            desc_names = [
                all_concepts_map[did].name
                for did in descendants_map.get(sid, [])
                if did in all_concepts_map
            ]
            # Strict bi-temporal safety: never leak current-state dossiers into historical queries.
            dossier_dict = (
                None
                if is_temporal
                else (c.dossier.model_dump() if c.dossier is not None else None)
            )
            formatted_concepts.append({
                "concept_id": str(v.id),
                "name": c.name,
                "aliases": c.aliases,
                "kind": c.kind,
                "definition": c.definition,
                "scope_in": c.scope_in,
                "scope_out": c.scope_out,
                "origin": c.origin,
                "depth": c.depth,
                "parents": parents_by_cid.get(sid, []),
                "descendants": desc_names,
                "associations": assocs_by_cid.get(sid, []),
                "telemetry": c.telemetry.model_dump(),
                "dossier": dossier_dict,
                "dossier_suppressed_for_temporal_query": bool(is_temporal and c.dossier is not None),
                "match_source": source_kind,
                "distance": float(dist),
            })

        return formatted_concepts, concept_triples, bridged_entities

    async def _retrieve_communities(
        self, query_vec: List[float], p: QueryParam, space: str
    ) -> List[Dict[str, Any]]:
        """Retrieve community reports relevant to the question.

        Returns an empty list when no communities have been built, so global mode
        degrades to relation ranking rather than failing.
        """
        # Over-fetch, then re-rank: the nearest report by cosine is not
        # necessarily the one that best answers a broad question.
        candidates = max(p.top_k, p.top_k * max(1, self.config.community_candidate_multiplier))
        try:
            hits = await self.store.search_similar_communities(
                query_vec, top_k=candidates, space=space,
                level=getattr(p, "community_level", None))
        except Exception as e:
            logger.warning("Community search failed (%s); continuing without reports.", e)
            return []
        if not hits:
            return []

        out = []
        for vertex, distance in hits:
            payload = vertex.payload or {}
            out.append({
                "community_id": vertex.id,
                "level": int(payload.get("level", 0)),
                "title": payload.get("title"),
                "summary": payload.get("summary"),
                "findings": payload.get("findings") or [],
                "rating": float(payload.get("rating") or 0.0),
                "size": int(payload.get("size") or 0),
                "distance": float(distance),
            })

        ranked = self._rank_communities(out, p.top_k)
        await self._warn_if_communities_stale(space)
        return ranked

    async def _warn_if_communities_stale(self, space: str) -> None:
        """Warn when community reports predate the graph they summarise.

        Communities are derived data; indexing after a build leaves them
        describing a graph that no longer exists.
        """
        try:
            built = await self.store.oldest_community_build(space=space)
            written = await self.store.latest_graph_write(space=space)
        except Exception:
            return
        if built and written and written > built:
            logger.warning(
                "Community reports were built at %s but the graph was written at %s; "
                "run build_communities() to refresh them.", built, written,
            )

    def _rank_communities(self, communities: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        """Blend similarity with the report's importance and size.

        A narrow cluster's summary can sit closer to a short, broad query than a
        central cluster's simply because it covers less ground. Ranking on
        similarity alone therefore answers "what are the main themes?" from a
        niche corner of the graph.

        Each signal is scored on its own absolute scale rather than min-max
        normalised across the candidates. Min-max is wrong here: over a handful
        of candidates it stretches a 0.04 cosine gap into the full range, so a
        negligible similarity edge dominates every other signal. Absolute scaling
        keeps a decisive similarity margin decisive and a trivial one trivial.
        """
        w_sim = self.config.community_weight_similarity
        w_imp = self.config.community_weight_importance
        w_size = self.config.community_weight_size

        largest = max((c["size"] for c in communities), default=0)
        size_scale = math.log1p(largest) or 1.0

        for c in communities:
            similarity = 1.0 - c["distance"]           # cosine distance -> similarity
            importance = min(max(c["rating"], 0.0), 10.0) / 10.0
            # Log-scaled: an 80-entity community is not 20x as central as a 4-entity one.
            breadth = math.log1p(c["size"]) / size_scale
            c["score"] = round(w_sim * similarity + w_imp * importance + w_size * breadth, 6)

        communities.sort(key=lambda c: (-c["score"], c["distance"]))
        return communities[:top_k]

    async def _global_relations(self, p: QueryParam, query_vec: List[float], space: str) -> List[Dict[str, Any]]:
        """Collect graph-wide relations for 'global'/'hybrid' modes.

        Uses relation embeddings when ``embed_relations`` is enabled; otherwise
        enumerates relations and ranks them by keyword overlap, which is still
        far better than returning whichever rows were read first.
        """
        limit = p.top_k * 5

        if self.config.embed_relations:
            hits = await self.store.search_similar_relations(query_vec, top_k=limit, space=space)
            if hits:
                resolved = []
                for edge, _dist in hits:
                    from_v, to_v = await self.store.get_relation_endpoints(edge)
                    if from_v is None or to_v is None:
                        continue
                    resolved.append(self._format_triple(edge, from_v, to_v))
                return resolved

        candidates = [
            self._format_triple(edge, from_v, to_v)
            for edge, from_v, to_v in await self.store.get_all_relations(limit=limit, space=space)
        ]
        return self._rank_by_keywords(candidates, p.hl_keywords + p.ll_keywords, limit)

    @staticmethod
    def _format_triple(edge: Any, from_v: Vertex, to_v: Vertex, hops: int = 1) -> Dict[str, Any]:
        payload = edge.payload or {}
        asserted = getattr(edge, "updated_at", None) or getattr(edge, "created_at", None)
        return {
            "src_id": from_v.payload.get("name", from_v.id),
            "tgt_id": to_v.payload.get("name", to_v.id),
            # Identifiers, kept alongside the display names. Reranking needs to
            # look a relation up (its embedding) and to know which vertices it
            # joins; names are ambiguous and are what the prompt renders.
            "edge_id": getattr(edge, "id", None),
            "src_key": from_v.id,
            "tgt_key": to_v.id,
            "relation_type": edge.relation_type,
            "description": payload.get("description", ""),
            "weight": payload.get("weight", 1),
            "negated": bool(payload.get("negated", False)),
            "confidence": float(payload.get("confidence", 1.0)),
            # Validity: when the fact held in the world.
            "valid_from": payload.get("valid_from"),
            "valid_to": payload.get("valid_to"),
            # Transaction time: when this system believed it. Both axes travel
            # with the triple so as_believed_at can filter downstream without
            # another read.
            "t_created": payload.get("t_created"),
            "t_expired": payload.get("t_expired"),
            "superseded_by": payload.get("superseded_by"),
            "asserted_at": asserted.isoformat() if asserted else None,
            # Distance from the entity the query matched. Ranking puts nearer
            # relations first, so truncation sheds the most tenuous ones.
            "hops": hops,
        }


    _DECOMPOSE_PROMPT = (
        "Does this question compare, order, count, or measure the gap between "
        "TWO OR MORE distinct facts or events? If yes, list each fact/event as a "
        "short standalone search phrase, one per line. If the question is about "
        "a single fact, reply with exactly: NONE.\n\nQuestion: {question}"
    )

    async def _decompose_question(self, question: str) -> Optional[List[str]]:
        """Split a multi-aspect question into per-aspect retrieval phrases.

        Applied uniformly rather than routed by question category: the engine
        has no oracle for what kind of question it was handed, and a benchmark
        harness must not use one either. Single-aspect questions come back NONE
        and cost one small completion.
        """
        try:
            out = await self.llm.chat_completion(
                [{"role": "user",
                  "content": self._DECOMPOSE_PROMPT.format(question=question)}],
                role="auxiliary")
        except Exception:
            return None                      # retrieval degrades to single-query
        lines = [l.strip("-• \t") for l in (out or "").splitlines()]
        lines = [l for l in lines if l and l.upper() != "NONE" and len(l) > 8]
        # One aspect is just the question again; more than four is the model
        # shredding rather than decomposing.
        return lines[:4] if 2 <= len(lines) else None

    def _filter_temporal(self, triples: List[Dict[str, Any]], p: QueryParam,
                         sort: bool = True) -> List[Dict[str, Any]]:
        """Apply supersession and as-of filtering, newest assertion first.

        A relation with no stated validity matches every ``as_of`` date. That is
        the whole point of leaving validity absent: the corpus said nothing about
        when the fact held, so it is treated as holding throughout rather than
        being filtered away.
        """
        include_superseded = (
            p.include_superseded if p.include_superseded is not None
            else self.config.include_superseded
        )

        kept = []
        for t in triples:
            if p.as_believed_at:
                if p.as_of and not _valid_at(t.get("valid_from"), t.get("valid_to"), p.as_of):
                    continue
                if include_superseded:
                    if t.get("t_created") and t["t_created"] > p.as_believed_at:
                        continue
                else:
                    if t.get("superseded_by") and t.get("t_expired") is None:
                        continue
                    if not _known_at(
                        t.get("t_created"), t.get("t_expired"), p.as_believed_at
                    ):
                        continue
            elif p.as_of:
                if not _valid_at(t.get("valid_from"), t.get("valid_to"), p.as_of):
                    continue
                if t.get("superseded_by") and not include_superseded:
                    has_stated_validity = (
                        t.get("valid_from") is not None or t.get("valid_to") is not None
                    )
                    if not has_stated_validity:
                        continue
            else:
                if t.get("superseded_by") and not include_superseded:
                    continue
            kept.append(t)

        # Nearest hop first, then most recently asserted, so a later
        # contradicting fact leads the context even when supersession did not
        # apply. Hop order dominates because assertion time across a corpus is
        # close to arbitrary: without it a three-hop edge indexed last would
        # displace an adjacent one when the token budget truncates.
        if not sort:
            # The caller supplied a meaningful order — relation search returns by
            # similarity — and re-sorting would discard it.
            return kept

        # Two passes rather than one composite key, because the two orders run in
        # opposite directions and Python's sort is stable: the second pass makes
        # hop count dominant while preserving newest-first within each hop.
        kept.sort(key=lambda t: (t.get("asserted_at") or "", t.get("weight", 1)), reverse=True)
        kept.sort(key=lambda t: t.get("hops", 1))
        return kept

    @staticmethod
    def _rank_by_keywords(triples: List[Dict[str, Any]], keywords: List[str], limit: int) -> List[Dict[str, Any]]:
        """Order global-mode relations by keyword overlap.

        Global mode has no per-relation vector to search against, so without this
        it returns whatever ``get_all_relations`` happened to read first.
        """
        terms = {k.lower() for k in keywords if k}

        def score(t: Dict[str, Any]) -> tuple:
            haystack = " ".join([
                str(t.get("src_id", "")), str(t.get("tgt_id", "")),
                str(t.get("relation_type", "")), str(t.get("description", ""))
            ]).lower()
            overlap = sum(1 for term in terms if term in haystack)
            # Weight breaks ties: a relation corroborated by several chunks is
            # more likely to matter than one seen once.
            return (overlap, int(t.get("weight", 1)))

        return sorted(triples, key=score, reverse=True)[:limit]

    @staticmethod
    def _merge_by_rrf(channels: List[List[Dict[str, Any]]], k: int = 60) -> List[Dict[str, Any]]:
        """Reciprocal rank fusion across any number of ranked channels.

        score(d) = sum over channels of 1 / (k + rank(d))

        The alternative to a hand-set quota. A quota needs a constant that says
        how much of the context each channel deserves, and the blind comparison
        could not settle that constant: 0.5 led on entity and thematic
        questions while 1.0 led on chain questions, and the two graphs
        disagreed overall. RRF needs no such constant — a document ranked well
        by two channels outranks one ranked well by a single channel, and
        agreement between channels does the work the quota was guessing at.

        k=60 is the value from the original TREC work; it damps the difference
        between the top ranks so a channel cannot dominate on its first result
        alone.
        """
        scores: Dict[str, float] = {}
        seen: Dict[str, Dict[str, Any]] = {}
        for channel in channels:
            for rank, triple in enumerate(channel, start=1):
                key = "\u0000".join((
                    str(triple.get("edge_id") or ""),
                    str(triple.get("src_id", "")).lower(),
                    str(triple.get("relation_type", "")).lower(),
                    str(triple.get("tgt_id", "")).lower(),
                ))
                scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
                # Keep the first sighting: channels order by their own criteria
                # and the earliest is the best that channel had to offer.
                seen.setdefault(key, triple)
        return [seen[key] for key in sorted(scores, key=lambda x: -scores[x])]

    @staticmethod
    def _triple_tokens(triple: Dict[str, Any]) -> Set[str]:
        """Content words of a triple, for measuring overlap between two of them."""
        text = " ".join(str(triple.get(f, "")) for f in
                        ("src_id", "relation_type", "tgt_id", "description"))
        return {w for w in re.findall(r"[\w-]+", text.lower()) if len(w) > 2}

    # Two relations joining the same pair of entities are usually one fact
    # said twice — "uses Disney+" and "subscribed_to Disney+". Not always,
    # though: "produces 737" and "discontinued 737" share endpoints and are
    # both worth keeping. So this is weighted as a strong hint rather than
    # certainty, high enough to lose a close contest and too low to bury
    # anything on its own.
    _SAME_ENDPOINTS_REDUNDANCY = 0.6

    @classmethod
    def _redundancy(cls, a: Dict[str, Any], b: Dict[str, Any]) -> float:
        """How much of `b` is already said by `a`, in [0, 1].

        Two signals, whichever is stronger. Word overlap catches restatement
        across different entity pairs. Shared endpoints catch the case word
        overlap measures badly: `_dedupe_triples` has already removed exact
        (subject, predicate, object) repeats, so a surviving restatement is one
        whose description is worded differently — and those differing words
        drag Jaccard down to around 0.25 precisely when the two triples are
        most redundant, which is backwards.

        Deliberately lexical rather than embedding-based. Measuring by
        embedding would be sharper on pure paraphrase, but it needs the vectors,
        which is another read per candidate to reorder the few that survive
        truncation. If measurement shows paraphrase slipping through, that is
        the upgrade — the interface here does not change.
        """
        ta, tb = cls._triple_tokens(a), cls._triple_tokens(b)
        jaccard = len(ta & tb) / len(ta | tb) if ta and tb else 0.0
        same_endpoints = (
            str(a.get("src_id", "")).lower() == str(b.get("src_id", "")).lower()
            and str(a.get("tgt_id", "")).lower() == str(b.get("tgt_id", "")).lower()
            and bool(a.get("src_id"))
        )
        return max(jaccard, cls._SAME_ENDPOINTS_REDUNDANCY if same_endpoints else 0.0)

    @classmethod
    def _apply_mmr(cls, triples: List[Dict[str, Any]], lambda_: float,
                   limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Reorder by maximal marginal relevance.

        Relevance here is the incoming order — whatever RRF or the quota
        decided — so this only ever demotes a candidate for being redundant
        with one already chosen. It never promotes on diversity alone, which is
        what keeps a low lambda from filling the context with unrelated facts.

        Greedy and O(n^2) in the candidate count, which is fine: this runs on a
        merged list of tens, after truncation would otherwise have thrown most
        of it away.
        """
        if not triples or lambda_ >= 1.0:
            return triples[:limit] if limit else triples
        lambda_ = max(0.0, lambda_)
        n = len(triples)
        # Rank position stands in for relevance, normalised so it is comparable
        # with the redundancy term.
        relevance = {i: 1.0 - (i / n) for i in range(n)}
        remaining = set(range(n))
        chosen: List[int] = []
        target = min(limit or n, n)
        while remaining and len(chosen) < target:
            best, best_score = None, float("-inf")
            for i in sorted(remaining):
                penalty = max((cls._redundancy(triples[i], triples[j])
                               for j in chosen), default=0.0)
                score = lambda_ * relevance[i] - (1.0 - lambda_) * penalty
                if score > best_score:
                    best, best_score = i, score
            assert best is not None
            chosen.append(best)
            remaining.discard(best)
        return [triples[i] for i in chosen]

    @staticmethod
    def _rerank_by_node_distance(
        triples: List[Dict[str, Any]],
        distances: Dict[str, int],
    ) -> List[Dict[str, Any]]:
        """Order by graph distance from the entities the question matched.

        `hops` on a triple is only meaningful for the traversal channel; the
        relation-embedding and lexical channels set it to 1 because they never
        walked anywhere. `distances` is the real hop count per vertex, built
        from the traversal, so a relation those channels found far from
        anything the question mentioned is ranked as far.

        A relation neither endpoint of which was reached keeps its incoming
        position rather than being dropped: not reaching it is exactly why the
        other channels exist. Sorting is stable, so within one distance the
        merge order survives.
        """
        if not distances:
            return triples
        unreached = max(distances.values(), default=0) + 1

        def distance(t: Dict[str, Any]) -> int:
            ends = [distances.get(str(t.get(k))) for k in ("src_key", "tgt_key")]
            found = [d for d in ends if d is not None]
            return min(found) if found else unreached

        return sorted(triples, key=distance)

    @staticmethod
    def _merge_by_quota(
        traversed: List[Dict[str, Any]],
        seeded: List[Dict[str, Any]],
        quota: float,
    ) -> List[Dict[str, Any]]:
        """Interleave two retrieval channels, reserving a share for the second.

        Ranking the pool by one score instead hands every slot to whichever
        channel scores higher on that question, discarding what the other found:
        measured, a pooled ranking reproduced the relation channel's results
        exactly across four evaluation questions. Interleaving keeps both.

        Which channel suits a given question is not predictable from the question
        alone — it varies with the corpus and the extraction model. On one graph
        traversal won on a well-connected entity and the relation channel lost;
        on another built from the same corpus by a different model, the reverse.
        Hence a quota rather than a rule for choosing between them.

        Either channel being empty yields the other unchanged, so this is inert
        when relation embeddings are off.
        """
        if not seeded:
            return traversed
        if not traversed:
            return seeded
        quota = min(max(quota, 0.0), 1.0)
        out, i, j = [], 0, 0
        while i < len(traversed) or j < len(seeded):
            # Emit from whichever channel is under its share of what is out so far.
            want_seeded = (len(out) + 1) * quota > j
            if want_seeded and j < len(seeded):
                out.append(seeded[j])
                j += 1
            elif i < len(traversed):
                out.append(traversed[i])
                i += 1
            elif j < len(seeded):
                out.append(seeded[j])
                j += 1
        return out

    @staticmethod
    def _dedupe_triples(triples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate relations that entity-hop and global passes both found.

        Includes ``edge_id`` when present so distinct belief epochs (for example,
        an ``A -> B -> A`` revert or a polarity flip) stay distinct, while the
        same stored edge reached by multiple channels still collapses once.
        """
        seen = set()
        out = []
        for t in triples:
            key = (
                str(t.get("edge_id") or ""),
                str(t.get("src_id")).lower(),
                str(t.get("relation_type")).lower(),
                str(t.get("tgt_id")).lower(),
            )
            if key in seen:
                continue
            seen.add(key)
            out.append(t)
        return out

    # --------------------------------------------------------------- synthesis

    async def query(
        self,
        question: str,
        param: Optional[QueryParam] = None,
        top_k: Optional[int] = None
    ) -> Union[Dict[str, Any], Any]:
        """Execute RAG query with support for multiple retrieval modes, dual-level keywords, token budgeting, and streaming."""
        p = param or QueryParam()
        if top_k is not None:
            p.top_k = top_k

        if p.only_need_context:
            return await self.query_data(question, param=p)

        data_res = await self.query_data(question, param=p)
        mode = p.mode.lower()

        if mode == "bypass":
            messages = [{"role": "system", "content": "You are a helpful AI assistant."}]
            if p.conversation_history:
                messages.extend(p.conversation_history)
            messages.append({"role": "user", "content": question})

            if p.stream:
                return self.llm.chat_completion_stream(messages, role="synthesis")
            answer = await self.llm.chat_completion(messages, role="synthesis")
            return {
                "question": question, "answer": answer, "mode": mode,
                "retrieved_documents": [], "retrieved_entities": [], "retrieved_graph_triples": []
            }

        data = data_res["data"]
        doc_passages = [
            f"Chunk [{idx + 1}] ({chunk['metadata'].get('document', 'Doc')})"
            f"{format_signal_tag(chunk.get('signals'))}{format_value_tag(chunk.get('value'))}: "
            f"{chunk['content']}"
            for idx, chunk in enumerate(data["chunks"])
        ]
        entity_passages = [
            f"- Entity {e['entity_name']} ({e['entity_type']}){format_signal_tag(e.get('signals'))}"
            f"{format_value_tag(e.get('value'))}{format_decision_tag(e.get('decision'))}: "
            f"{e['description']}"
            for e in data["entities"]
        ]
        # Negated relations are rendered explicitly. Stored as a positive
        # predicate with a flag, they would otherwise read to the model as an
        # assertion that the relation holds.
        def _validity(r: Dict[str, Any]) -> str:
            """The stored period, rendered so the model can order and subtract.

            Without this the dates reach the graph and stop there: a relation
            carrying valid_from is indistinguishable in the prompt from one that
            never had a date, and questions of the form "which came first" or
            "how long between" are unanswerable from a graph that holds the
            answer.
            """
            if not self.config.render_relation_validity:
                return ""
            vf, vt = r.get("valid_from"), r.get("valid_to")
            if vf and vt:
                return f" [valid {vf} to {vt}]"
            if vf:
                return f" [from {vf}]"
            if vt:
                return f" [until {vt}]"
            return ""

        include_beliefs_ctx = (
            p.include_beliefs_in_context
            if p.include_beliefs_in_context is not None
            else self.config.include_beliefs_in_context
        )

        def _belief_tag(r: Dict[str, Any]) -> str:
            if not include_beliefs_ctx or r.get("posterior_prob") is None:
                return ""
            sr = r.get("source_reliabilities")
            num_src = len(sr) if isinstance(sr, dict) else None
            return format_belief_tag(
                r.get("posterior_prob"),
                r.get("entropy_bits"),
                r.get("conflict_score"),
                num_sources=num_src,
            )

        triple_passages = [
            f"- ({r['src_id']}) --[{'NOT ' if r.get('negated') else ''}{r['relation_type']}"
            f" (weight={r['weight']})]--> ({r['tgt_id']}){_validity(r)}"
            f"{format_signal_tag(r.get('signals'))}{format_value_tag(r.get('value'))}"
            f"{_belief_tag(r)}{format_decision_tag(r.get('decision'))}: {r['description']}"
            for r in data["relationships"]
        ]

        # Community reports carry corpus-level structure that no single passage
        # holds, so they lead the context when present.
        community_passages = []
        for c in data.get("communities", []):
            findings = " ".join(
                f"{f.get('summary', '')}: {f.get('explanation', '')}" for f in (c.get("findings") or [])
            )
            community_passages.append(
                f"- {c.get('title')} (importance {c.get('rating')}, {c.get('size')} entities): "
                f"{c.get('summary')} {findings}".strip()
            )
        community_context = (
            _truncate_by_tokens(community_passages, _share(p.max_total_tokens, 3))
            if community_passages else "None"
        )

        concept_passages = []
        for c in data.get("concepts", []):
            parts = [
                f"- Concept {c.get('name')} ({c.get('kind')}){format_signal_tag(c.get('signals'))}"
                f"{format_value_tag(c.get('value'))}: "
                f"{c.get('definition') or ''}".strip()
            ]
            if c.get("scope_in"):
                parts.append(f"  Scope: {c['scope_in']}")
            if c.get("parents"):
                parts.append(f"  Parents: {', '.join(c['parents'])}")
            if c.get("descendants"):
                parts.append(f"  Sub-concepts: {', '.join(c['descendants'][:8])}")
            for assoc in (c.get("associations") or [])[:6]:
                rat = f" ({assoc['rationale']})" if assoc.get("rationale") else ""
                parts.append(
                    f"  {assoc.get('relation_type')}: {assoc.get('target_name')}{rat}"
                )
            dossier = c.get("dossier")
            if isinstance(dossier, dict):
                if dossier.get("summary"):
                    parts.append(f"  Summary: {dossier['summary']}")
                for cl in (dossier.get("key_claims") or [])[:5]:
                    parts.append(f"  Claim: {cl.get('claim', '')}")
                for tn in (dossier.get("tensions") or [])[:4]:
                    parts.append(f"  Tension: {tn.get('summary', '')}")
                if dossier.get("temporal_evolution"):
                    parts.append(f"  Evolution: {dossier['temporal_evolution']}")
            concept_passages.append("\n".join(parts))

        concept_budget = (
            p.max_concept_tokens
            if p.max_concept_tokens is not None
            else _share(p.max_total_tokens, 4)
        )
        concept_context = (
            _truncate_by_tokens(concept_passages, concept_budget)
            if concept_passages else ""
        )
        concept_section = (
            f"\nRetrieved Semantic Concepts:\n{concept_context}\n"
            if concept_context else ""
        )

        doc_context = _truncate_by_tokens(doc_passages, _share(p.max_total_tokens, 2)) if doc_passages else "None"
        entity_context = _truncate_by_tokens(entity_passages, p.max_entity_tokens) if entity_passages else "None"
        graph_context = _truncate_by_tokens(triple_passages, p.max_relation_tokens) if triple_passages else "None"

        ref_list_str = "\n".join([
            f"- [{idx + 1}] {chunk['metadata'].get('document', 'Document Chunk ' + str(chunk['chunk_id']))}"
            for idx, chunk in enumerate(data["chunks"])
        ])

        prompt = f"""---Role---
You are an expert AI assistant synthesizing information from a Knowledge Base operating in '{mode}' retrieval mode.
Your answer should be formatted in: {p.response_type}.

---Retrieved Context---

Knowledge Base Themes (summaries of clustered subgraphs):
{community_context}
{concept_section}
Retrieved Document Passages:
{doc_context}

Retrieved Key Entities:
{entity_context}

Retrieved Graph Relationships:
{graph_context}

Reference Document List:
{ref_list_str or 'None'}

---User Question---
{question}

---Instructions---
1. Answer the question directly using facts from the context.
2. If citing specific document chunks, refer to them using reference IDs like [1], [2].
3. If the retrieved context does not answer the question, say so plainly instead of guessing.
4. Format your response cleanly using Markdown.
"""

        messages = [{"role": "system", "content": "You are a helpful Knowledge Graph RAG assistant."}]
        if p.conversation_history:
            messages.extend(p.conversation_history)
        messages.append({"role": "user", "content": prompt})

        if p.stream:
            return self.llm.chat_completion_stream(messages, role="synthesis")

        answer = await self.llm.chat_completion(messages, role="synthesis")

        return {
            "question": question,
            "answer": answer,
            "mode": mode,
            "keywords": data_res["metadata"]["keywords"],
            "retrieved_documents": data["chunks"],
            "retrieved_entities": [e["entity_name"] for e in data["entities"]],
            "retrieved_graph_triples": [
                f"({r['src_id']}) --[{r['relation_type']}]--> ({r['tgt_id']})"
                for r in data["relationships"]
            ],
            "retrieved_communities": [c["title"] for c in data.get("communities", [])],
            "retrieved_concepts": [c["name"] for c in data.get("concepts", [])],
            "references": data["references"]
        }

    async def agentic_query(
        self,
        question: str,
        param: Optional[QueryParam] = None,
        *,
        max_steps: int = 3,
        max_subqueries: int = 4,
        top_k: Optional[int] = None,
        answer_instructions: Optional[str] = None,
        chronological_chunks: bool = True,
    ) -> Dict[str, Any]:
        """Multi-step agentic search loop over the hybrid PostgreSQL knowledge graph.

        Executes iterative plan -> retrieve -> critique -> refine rounds using
        ``query_data()`` plus direct graph entity/mention expansion before
        synthesizing the final answer over the merged, deduplicated evidence pool.
        """
        class _AgenticSearchPlan(BaseModel):
            subqueries: List[str] = Field(
                default_factory=list,
                description="2 to 4 complementary search queries covering every entity, facet, synonym, photo/attachment detail, and temporal angle of the question.",
            )
            target_entities: List[str] = Field(
                default_factory=list,
                description="Up to 3 exact entity or person names to inspect directly in the knowledge graph.",
            )

        class _AgenticEvidenceCritique(BaseModel):
            sufficient: bool = Field(
                description="True only if the retrieved passages and graph relations already provide complete, unambiguous evidence for every facet, enumeration item, date, and speaker in the question."
            )
            missing_facets: str = Field(
                default="",
                description="Brief note on what is still missing or uncertain (empty if sufficient).",
            )
            follow_up_queries: List[str] = Field(
                default_factory=list,
                description="Up to 3 targeted new search queries (not repeating prior queries) to recover missing items, alternate phrasings, dates, or events.",
            )
            inspect_entities: List[str] = Field(
                default_factory=list,
                description="Up to 3 additional entity or person names to expand directly via graph neighborhood and mention lookup.",
            )

        p = param if param is not None else QueryParam()
        if top_k is not None:
            p = _dc_replace(p, top_k=top_k)
        mode = p.mode
        valid_modes = ("local", "global", "hybrid", "mix", "naive", "bypass")
        if mode not in valid_modes:
            raise ValueError(f"Unknown query mode {mode!r}; expected one of {list(valid_modes)}.")

        target_space = p.space or self.config.space
        steps_cap = max(1, int(max_steps))
        subq_cap = max(1, int(max_subqueries))

        # Unified deduplicated evidence pools
        chunks_by_id: Dict[str, Dict[str, Any]] = {}
        chunk_order: List[str] = []
        entities_by_key: Dict[str, Dict[str, Any]] = {}
        rels_by_key: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        comms_by_title: Dict[str, Dict[str, Any]] = {}
        concepts_by_name: Dict[str, Dict[str, Any]] = {}
        refs_seen: Set[str] = set()
        references: List[Dict[str, Any]] = []

        executed_queries: List[str] = []
        executed_queries_norm: Set[str] = set()
        inspected_entities: List[str] = []
        inspected_entities_norm: Set[str] = set()

        def _merge_qd(qd: Dict[str, Any]) -> Tuple[int, int]:
            d = qd.get("data") or {}
            new_c = 0
            new_r = 0
            for ch in d.get("chunks") or []:
                cid = str(ch.get("chunk_id") or ch.get("id") or hash(ch.get("content", "")))
                if cid not in chunks_by_id:
                    chunks_by_id[cid] = ch
                    chunk_order.append(cid)
                    new_c += 1
            for ent in d.get("entities") or []:
                ekey = str(ent.get("entity_name") or "").strip().lower()
                if ekey and ekey not in entities_by_key:
                    entities_by_key[ekey] = ent
            for rel in d.get("relationships") or []:
                rkey = (
                    str(rel.get("src_id") or "").lower(),
                    str(rel.get("relation_type") or "").lower(),
                    str(rel.get("tgt_id") or "").lower(),
                    rel.get("valid_from"),
                    rel.get("valid_to"),
                    bool(rel.get("negated", False)),
                )
                if rkey not in rels_by_key:
                    rels_by_key[rkey] = rel
                    new_r += 1
            for com in d.get("communities") or []:
                t = str(com.get("title") or "")
                if t and t not in comms_by_title:
                    comms_by_title[t] = com
            for con in d.get("concepts") or []:
                n = str(con.get("name") or "")
                if n and n not in concepts_by_name:
                    concepts_by_name[n] = con
            for ref in d.get("references") or []:
                r_key = json.dumps(ref, sort_keys=True, default=str) if isinstance(ref, dict) else str(ref)
                if r_key not in refs_seen:
                    refs_seen.add(r_key)
                    references.append(ref)
            return new_c, new_r

        async def _expand_entities(names: Sequence[str]) -> Tuple[int, int]:
            added_c = 0
            added_r = 0
            new_names = []
            for nm in names:
                cleaned = str(nm or "").strip()
                if cleaned and cleaned.lower() not in inspected_entities_norm:
                    inspected_entities_norm.add(cleaned.lower())
                    inspected_entities.append(cleaned)
                    new_names.append(cleaned)
            if not new_names:
                return 0, 0

            believed_cutoff = _parse_instant(p.as_believed_at) if p.as_believed_at else None
            found_ids: List[str] = []
            for nm in new_names:
                try:
                    v = await self.store.find_entity_by_name(nm, space=target_space)
                except Exception:
                    v = None
                if v is None:
                    continue
                if believed_cutoff is not None:
                    gated = await self._filter_entities_as_believed_at(
                        [(v, 0.0)],
                        believed_cutoff,
                        space=target_space,
                    )
                    if not gated:
                        continue
                    v = gated[0][0]
                found_ids.append(str(v.id))
                ename = str(v.payload.get("name") or nm)
                if ename.lower() not in entities_by_key:
                    entities_by_key[ename.lower()] = {
                        "entity_name": ename,
                        "entity_type": v.payload.get("type", "Concept"),
                        "description": v.payload.get("description", ""),
                    }
                try:
                    nbrs = await self.store.get_neighborhood(
                        v.id,
                        max_hops=1,
                        space=target_space,
                        direction="both",
                        as_of=p.as_of,
                        as_believed_at=p.as_believed_at,
                        include_superseded=bool(p.include_superseded),
                    )
                except Exception:
                    nbrs = []
                for edge, src_v, tgt_v in nbrs:
                    ep = edge.payload or {}
                    src_name = (src_v.payload or {}).get("name", str(edge.from_id))
                    tgt_name = (tgt_v.payload or {}).get("name", str(edge.to_id))
                    rel_dict = {
                        "src_id": src_name,
                        "tgt_id": tgt_name,
                        "relation_type": edge.relation_type,
                        "description": ep.get("description", ""),
                        "weight": ep.get("weight", 1.0),
                        "valid_from": ep.get("valid_from"),
                        "valid_to": ep.get("valid_to"),
                        "negated": bool(ep.get("negated", False)),
                    }
                    rkey = (
                        src_name.lower(),
                        str(edge.relation_type).lower(),
                        tgt_name.lower(),
                        rel_dict["valid_from"],
                        rel_dict["valid_to"],
                        rel_dict["negated"],
                    )
                    if rkey not in rels_by_key:
                        rels_by_key[rkey] = rel_dict
                        added_r += 1

            if found_ids:
                try:
                    mention_docs = await self.store.find_chunks_mentioning(
                        found_ids,
                        limit=max(6, p.top_k),
                        space=target_space,
                        exclude_ids=list(chunks_by_id.keys()),
                    )
                except Exception:
                    mention_docs = []
                for dv in mention_docs:
                    if believed_cutoff is not None and not _created_at_or_before(dv, believed_cutoff):
                        continue
                    cid = str(dv.id)
                    if cid not in chunks_by_id:
                        chunks_by_id[cid] = {
                            "chunk_id": cid,
                            "content": (dv.payload or {}).get("text", ""),
                            "metadata": (dv.payload or {}).get("metadata") or {},
                        }
                        chunk_order.append(cid)
                        added_c += 1
            return added_c, added_r

        async def _run_queries(queries: Sequence[str]) -> Tuple[int, int]:
            to_run: List[str] = []
            for q_str in queries:
                cleaned = str(q_str or "").strip()
                norm = cleaned.lower()
                if cleaned and norm not in executed_queries_norm:
                    executed_queries_norm.add(norm)
                    executed_queries.append(cleaned)
                    to_run.append(cleaned)
            if not to_run:
                return 0, 0
            step_qp = _dc_replace(
                p,
                hl_keywords=None,
                ll_keywords=None,
                subqueries=None,
                only_need_context=False,
            )
            results = await asyncio.gather(
                *(self.query_data(sq, step_qp) for sq in to_run),
                return_exceptions=True,
            )
            tot_c = 0
            tot_r = 0
            for res in results:
                if isinstance(res, dict):
                    nc, nr = _merge_qd(res)
                    tot_c += nc
                    tot_r += nr
            return tot_c, tot_r

        # Step 1: Decompose question into complementary search queries
        plan_prompt = (
            "You are a search planner for a bi-temporal knowledge graph over multi-session conversations and documents.\n"
            f"Break the user's question into up to {subq_cap} concise, complementary search queries that together uncover ALL relevant facts, "
            "alternate phrasings, enumeration items (e.g., all activities/books/events/hobbies), photo/image captions, and dates.\n"
            "Also list up to 3 exact entity or speaker names worth inspecting directly in the graph.\n\n"
            f"Question: {question}"
        )
        initial_queries: List[str] = [question]
        initial_entities: List[str] = []
        try:
            plan = await self.llm.chat_completion(
                messages=[{"role": "user", "content": plan_prompt}],
                response_format=_AgenticSearchPlan,
                role="auxiliary",
            )
            if isinstance(plan, _AgenticSearchPlan):
                initial_queries.extend(plan.subqueries[:subq_cap])
                initial_entities.extend(plan.target_entities[:3])
        except Exception as exc:
            logger.debug("Agentic planner fallback to direct query (%s)", str(exc)[:120])

        steps_taken = 1
        await _run_queries(initial_queries)
        if initial_entities:
            await _expand_entities(initial_entities)

        # Steps 2..max_steps: Self-critique evidence pool and fill any missing facets
        for _step_num in range(2, steps_cap + 1):
            digest_chunks = []
            for cid in chunk_order[:24]:
                ch = chunks_by_id[cid]
                doc_label = (ch.get("metadata") or {}).get("document", cid)
                snippet = str(ch.get("content") or "").replace("\n", " ")[:360]
                digest_chunks.append(f"- [{doc_label}] {snippet}")
            digest_rels = [
                f"- ({r['src_id']}) --[{r['relation_type']}]--> ({r['tgt_id']}) "
                f"[{r.get('valid_from') or '?'}..{r.get('valid_to') or 'open'}]: {str(r.get('description') or '')[:120]}"
                for r in list(rels_by_key.values())[:35]
            ]
            critic_prompt = (
                "You are reviewing the evidence retrieved so far to answer a user question.\n"
                "Check carefully whether any part of the question is still incomplete: missing items in a list/enumeration, "
                "missing dates or temporal context, missing shared photo/image descriptions, or confusion between two speakers.\n"
                "If the evidence is already sufficient (or clearly confirms a false premise / swapped speaker), set sufficient=true.\n"
                "Otherwise set sufficient=false and propose up to 3 NEW targeted follow-up queries (do NOT repeat prior queries) "
                "and/or up to 3 entity names to inspect.\n\n"
                f"Question: {question}\n"
                f"Queries already executed: {executed_queries}\n\n"
                f"Retrieved chunks ({len(chunk_order)} total, showing up to 24):\n"
                + ("\n".join(digest_chunks) if digest_chunks else "None")
                + f"\n\nRetrieved graph relations ({len(rels_by_key)} total, showing up to 35):\n"
                + ("\n".join(digest_rels) if digest_rels else "None")
            )
            try:
                critique = await self.llm.chat_completion(
                    messages=[{"role": "user", "content": critic_prompt}],
                    response_format=_AgenticEvidenceCritique,
                    role="auxiliary",
                )
            except Exception as exc:
                logger.debug("Agentic critic stopped early (%s)", str(exc)[:120])
                break

            if not isinstance(critique, _AgenticEvidenceCritique) or critique.sufficient:
                break

            new_qs = [
                q for q in critique.follow_up_queries[:3]
                if q and q.strip().lower() not in executed_queries_norm
            ]
            new_ents = [
                e for e in critique.inspect_entities[:3]
                if e and e.strip().lower() not in inspected_entities_norm
            ]
            if not new_qs and not new_ents:
                break

            steps_taken += 1
            added_c1, added_r1 = await _run_queries(new_qs)
            added_c2, added_r2 = await _expand_entities(new_ents)
            if (added_c1 + added_r1 + added_c2 + added_r2) == 0:
                break

        # Assemble final merged evidence, optionally ordered chronologically
        ordered_chunks = [chunks_by_id[cid] for cid in chunk_order]
        if chronological_chunks and ordered_chunks:
            def _chunk_chrono_key(item: Tuple[int, Dict[str, Any]]) -> Tuple[int, int, str, int]:
                orig_idx, ch = item
                meta = ch.get("metadata") or {}
                doc_s = str(meta.get("document") or meta.get("category") or "")
                m_sess = re.search(r"session_(\d+)", doc_s, re.IGNORECASE)
                if m_sess:
                    return (0, int(m_sess.group(1)), doc_s, orig_idx)
                content_head = str(ch.get("content") or "")[:160]
                m_iso = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", content_head)
                if m_iso:
                    return (1, 0, m_iso.group(1), orig_idx)
                return (2, orig_idx, doc_s, orig_idx)

            ordered_chunks = [ch for _, ch in sorted(enumerate(ordered_chunks), key=_chunk_chrono_key)]

        merged_entities = list(entities_by_key.values())
        merged_rels = list(rels_by_key.values())
        merged_comms = list(comms_by_title.values())
        merged_concepts = list(concepts_by_name.values())

        if p.only_need_context:
            return {
                "question": question,
                "mode": mode,
                "context": {
                    "chunks": ordered_chunks,
                    "entities": merged_entities,
                    "relationships": merged_rels,
                    "communities": merged_comms,
                    "concepts": merged_concepts,
                    "references": references,
                },
                "agentic_trace": {
                    "steps": steps_taken,
                    "queries_executed": executed_queries,
                    "entities_inspected": inspected_entities,
                    "total_chunks": len(ordered_chunks),
                    "total_entities": len(merged_entities),
                    "total_relationships": len(merged_rels),
                },
            }

        # Format full merged context (honoring caller token budgets; None = unlimited)
        doc_passages = [
            f"[{idx + 1}] {ch['content']}"
            + format_signal_tag(ch.get("signals"))
            + format_value_tag(ch.get("value"))
            for idx, ch in enumerate(ordered_chunks)
        ]
        entity_passages = [
            f"- {e['entity_name']} ({e.get('entity_type', 'Concept')}){format_signal_tag(e.get('signals'))}"
            f"{format_value_tag(e.get('value'))}{format_decision_tag(e.get('decision'))}: "
            f"{e.get('description', '')}"
            for e in merged_entities
        ]
        triple_passages = []
        for r in merged_rels:
            v_from = r.get("valid_from")
            v_to = r.get("valid_to")
            period = ""
            if v_from or v_to:
                period = f" [from {v_from or '?'} to {v_to or 'present'}]"
            neg = " [NEGATED]" if r.get("negated") else ""
            triple_passages.append(
                f"- ({r['src_id']}) --[{r['relation_type']}]{neg}--> ({r['tgt_id']}){period}"
                f"{format_signal_tag(r.get('signals'))}{format_value_tag(r.get('value'))}"
                f"{format_decision_tag(r.get('decision'))}: {r.get('description', '')}"
            )
        community_passages = [
            f"- {c.get('title')}: {c.get('summary', '')}" for c in merged_comms
        ]

        doc_context = _truncate_by_tokens(doc_passages, _share(p.max_total_tokens, 2)) if doc_passages else "None"
        entity_context = _truncate_by_tokens(entity_passages, p.max_entity_tokens) if entity_passages else "None"
        graph_context = _truncate_by_tokens(triple_passages, p.max_relation_tokens) if triple_passages else "None"
        community_context = _truncate_by_tokens(community_passages, _share(p.max_total_tokens, 3)) if community_passages else "None"
        ref_list_str = "\n".join([
            f"- [{idx + 1}] {(ch.get('metadata') or {}).get('document', 'Document Chunk ' + str(ch.get('chunk_id')))}"
            for idx, ch in enumerate(ordered_chunks)
        ])

        extra_guidance = f"\n5. {answer_instructions.strip()}" if answer_instructions else ""
        prompt = f"""---Role---
You are an expert AI assistant synthesizing information from a Knowledge Base after a {steps_taken}-step agentic search.
Your answer should be formatted in: {p.response_type}.

---Retrieved Context (Chronologically Ordered Passages + Knowledge Graph)---

Knowledge Base Themes:
{community_context}

Retrieved Document Passages:
{doc_context}

Retrieved Key Entities:
{entity_context}

Retrieved Graph Relationships:
{graph_context}

Reference Document List:
{ref_list_str or 'None'}

---User Question---
{question}

---Instructions---
1. Answer the question thoroughly and directly using all relevant facts from the retrieved passages and graph relationships.
2. When a question asks for multiple items, activities, books, events, or traits, combine every relevant mention across all retrieved sessions rather than stopping at the first match.
3. Pay strict attention to attribution (which person said or did each thing) and exact dates/relative time expressions anchored to each session header.
4. If citing specific document chunks, refer to them using reference IDs like [1], [2].{extra_guidance}
"""

        messages = [{"role": "system", "content": "You are a precise, thorough Knowledge Graph RAG assistant."}]
        if p.conversation_history:
            messages.extend(p.conversation_history)
        messages.append({"role": "user", "content": prompt})

        answer = await self.llm.chat_completion(messages, role="synthesis")

        return {
            "question": question,
            "answer": answer,
            "mode": mode,
            "keywords": {"high_level": [], "low_level": []},
            "retrieved_documents": ordered_chunks,
            "retrieved_entities": [e["entity_name"] for e in merged_entities],
            "retrieved_graph_triples": [
                f"({r['src_id']}) --[{r['relation_type']}]--> ({r['tgt_id']})"
                for r in merged_rels
            ],
            "retrieved_communities": [c["title"] for c in merged_comms],
            "retrieved_concepts": [c["name"] for c in merged_concepts],
            "references": references,
            "agentic_trace": {
                "steps": steps_taken,
                "queries_executed": executed_queries,
                "entities_inspected": inspected_entities,
                "total_chunks": len(ordered_chunks),
                "total_entities": len(merged_entities),
                "total_relationships": len(merged_rels),
            },
        }

    # ------------------------------------------------------------ Signals API

    def register_signal_spec(self, spec: SignalSpec) -> SignalSpec:
        """Register or override a ``SignalSpec`` on the underlying client."""
        return self.store.register_signal_spec(spec)

    def unregister_signal_spec(self, name: str) -> bool:
        """Remove an in-memory ``SignalSpec``."""
        return self.store.unregister_signal_spec(name)

    def list_registered_signal_specs(self) -> List[SignalSpec]:
        """List all in-memory registered ``SignalSpec`` definitions."""
        return self.store.list_registered_signal_specs()

    async def save_signal_spec(self, spec: SignalSpec) -> SignalSpec:
        """Persist a declarative ``SignalSpec`` in PostgreSQL for this realm."""
        return await self.store.save_signal_spec(spec)

    async def get_signal_spec(self, name: str) -> Optional[SignalSpec]:
        """Load a persisted ``SignalSpec`` from PostgreSQL."""
        return await self.store.get_signal_spec(name)

    async def list_signal_specs(self) -> List[SignalSpec]:
        """List all persisted ``SignalSpec`` definitions in PostgreSQL."""
        return await self.store.list_signal_specs()

    async def delete_signal_spec(self, name: str) -> bool:
        """Delete a persisted ``SignalSpec`` from PostgreSQL."""
        return await self.store.delete_signal_spec(name)

    async def emit_entity_signal(
        self,
        entity_id_or_name: Union[str, int],
        signal_name: str,
        delta: float,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = True,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> RippleReceipt:
        """Emit an additive signal on an entity and ripple across active RAG edges."""
        return await self.store.emit_entity_signal(
            entity_id_or_name,
            signal_name,
            delta,
            spec=spec,
            policy=policy,
            half_life_seconds=half_life_seconds,
            squash=squash,
            propagate=propagate,
            space=space,
            now=now,
        )

    async def set_entity_signal(
        self,
        entity_id_or_name: Union[str, int],
        signal_name: str,
        target: float,
        *,
        target_is_latent: bool = False,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = True,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> RippleReceipt:
        """Set an entity's direct signal to *target* and ripple the exact delta."""
        return await self.store.set_entity_signal(
            entity_id_or_name,
            signal_name,
            target,
            target_is_latent=target_is_latent,
            spec=spec,
            policy=policy,
            half_life_seconds=half_life_seconds,
            squash=squash,
            propagate=propagate,
            space=space,
            now=now,
        )

    async def clear_entity_signal(
        self,
        entity_id_or_name: Union[str, int],
        signal_name: str,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = True,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> RippleReceipt:
        """Retract an entity's direct signal to 0 and ripple the exact negative delta."""
        return await self.store.clear_entity_signal(
            entity_id_or_name,
            signal_name,
            spec=spec,
            policy=policy,
            half_life_seconds=half_life_seconds,
            squash=squash,
            propagate=propagate,
            space=space,
            now=now,
        )

    async def emit_concept_signal(
        self,
        concept_id_or_name: Union[str, int],
        signal_name: str,
        delta: float,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = True,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> RippleReceipt:
        """Emit an additive signal on a concept and ripple across the concept graph."""
        return await self.store.emit_concept_signal(
            concept_id_or_name,
            signal_name,
            delta,
            spec=spec,
            policy=policy,
            half_life_seconds=half_life_seconds,
            squash=squash,
            propagate=propagate,
            space=space,
            now=now,
        )

    async def set_concept_signal(
        self,
        concept_id_or_name: Union[str, int],
        signal_name: str,
        target: float,
        *,
        target_is_latent: bool = False,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = True,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> RippleReceipt:
        """Set a concept's direct signal to *target* and ripple the exact delta."""
        return await self.store.set_concept_signal(
            concept_id_or_name,
            signal_name,
            target,
            target_is_latent=target_is_latent,
            spec=spec,
            policy=policy,
            half_life_seconds=half_life_seconds,
            squash=squash,
            propagate=propagate,
            space=space,
            now=now,
        )

    async def clear_concept_signal(
        self,
        concept_id_or_name: Union[str, int],
        signal_name: str,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = True,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> RippleReceipt:
        """Retract a concept's direct signal to 0 and ripple the exact negative delta."""
        return await self.store.clear_concept_signal(
            concept_id_or_name,
            signal_name,
            spec=spec,
            policy=policy,
            half_life_seconds=half_life_seconds,
            squash=squash,
            propagate=propagate,
            space=space,
            now=now,
        )

    async def emit_document_signal(
        self,
        document_id: Union[str, int],
        signal_name: str,
        delta: float,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = False,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> RippleReceipt:
        """Emit an additive signal on a document chunk."""
        return await self.store.emit_document_signal(
            document_id,
            signal_name,
            delta,
            spec=spec,
            policy=policy,
            half_life_seconds=half_life_seconds,
            squash=squash,
            propagate=propagate,
            space=space,
            now=now,
        )

    async def set_document_signal(
        self,
        document_id: Union[str, int],
        signal_name: str,
        target: float,
        *,
        target_is_latent: bool = False,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = False,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> RippleReceipt:
        """Set a document chunk's direct signal."""
        return await self.store.set_document_signal(
            document_id,
            signal_name,
            target,
            target_is_latent=target_is_latent,
            spec=spec,
            policy=policy,
            half_life_seconds=half_life_seconds,
            squash=squash,
            propagate=propagate,
            space=space,
            now=now,
        )

    async def clear_document_signal(
        self,
        document_id: Union[str, int],
        signal_name: str,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = False,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> RippleReceipt:
        """Retract a document chunk's direct signal."""
        return await self.store.clear_document_signal(
            document_id,
            signal_name,
            spec=spec,
            policy=policy,
            half_life_seconds=half_life_seconds,
            squash=squash,
            propagate=propagate,
            space=space,
            now=now,
        )

    async def emit_source_signal(
        self,
        doc_key_or_source: str,
        signal_name: str,
        delta: float,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = False,
        exclude_shared_hubs: bool = False,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> List[RippleReceipt]:
        """Emit an additive signal on every chunk belonging to ``doc_key_or_source``."""
        return await self.store.emit_source_signal(
            doc_key_or_source,
            signal_name,
            delta,
            spec=spec,
            policy=policy,
            half_life_seconds=half_life_seconds,
            squash=squash,
            propagate=propagate,
            exclude_shared_hubs=exclude_shared_hubs,
            space=space,
            now=now,
        )

    async def clear_source_signal(
        self,
        doc_key_or_source: str,
        signal_name: str,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = False,
        exclude_shared_hubs: bool = False,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> List[RippleReceipt]:
        """Retract a direct signal across every chunk belonging to ``doc_key_or_source``."""
        return await self.store.clear_source_signal(
            doc_key_or_source,
            signal_name,
            spec=spec,
            policy=policy,
            half_life_seconds=half_life_seconds,
            squash=squash,
            propagate=propagate,
            exclude_shared_hubs=exclude_shared_hubs,
            space=space,
            now=now,
        )

    async def emit_relation_signal(
        self,
        edge_id: Union[str, int],
        signal_name: str,
        delta: float,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = True,
        now: Optional[datetime] = None,
    ) -> RippleReceipt:
        """Emit an additive signal on a relation edge and ripple across related relations."""
        return await self.store.emit_relation_signal(
            edge_id,
            signal_name,
            delta,
            spec=spec,
            policy=policy,
            half_life_seconds=half_life_seconds,
            squash=squash,
            propagate=propagate,
            now=now,
        )

    async def set_relation_signal(
        self,
        edge_id: Union[str, int],
        signal_name: str,
        target: float,
        *,
        target_is_latent: bool = False,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = True,
        now: Optional[datetime] = None,
    ) -> RippleReceipt:
        """Set a relation edge's direct signal and ripple the exact delta."""
        return await self.store.set_relation_signal(
            edge_id,
            signal_name,
            target,
            target_is_latent=target_is_latent,
            spec=spec,
            policy=policy,
            half_life_seconds=half_life_seconds,
            squash=squash,
            propagate=propagate,
            now=now,
        )

    async def clear_relation_signal(
        self,
        edge_id: Union[str, int],
        signal_name: str,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = True,
        now: Optional[datetime] = None,
    ) -> RippleReceipt:
        """Retract a relation edge's direct signal and ripple the exact negative delta."""
        return await self.store.clear_relation_signal(
            edge_id,
            signal_name,
            spec=spec,
            policy=policy,
            half_life_seconds=half_life_seconds,
            squash=squash,
            propagate=propagate,
            now=now,
        )

    async def propagate_entity_signals(
        self,
        entity_id_or_name: Union[str, int],
        *,
        signal_names: Optional[Sequence[str]] = None,
        policy: Optional[RipplePolicy] = None,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> List[RippleReceipt]:
        """Push an entity's existing direct signals outward through the graph."""
        return await self.store.propagate_entity_signals(
            entity_id_or_name,
            signal_names=signal_names,
            policy=policy,
            space=space,
            now=now,
        )

    async def propagate_across_relation(
        self,
        edge_id: Union[str, int],
        *,
        signal_names: Optional[Sequence[str]] = None,
        policy: Optional[RipplePolicy] = None,
        direction: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> List[RippleReceipt]:
        """Push existing direct entity signals across a relation edge."""
        return await self.store.propagate_across_relation(
            edge_id,
            signal_names=signal_names,
            policy=policy,
            direction=direction,
            now=now,
        )

    async def get_top_entities_by_signal(
        self,
        signal_name: str,
        *,
        limit: int = 10,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        descending: bool = True,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> List[Tuple[Vertex, float]]:
        """Rank entities by continuous-time decayed signal value."""
        return await self.store.get_top_entities_by_signal(
            signal_name,
            limit=limit,
            min_value=min_value,
            max_value=max_value,
            descending=descending,
            space=space,
            now=now,
        )

    async def get_top_concepts_by_signal(
        self,
        signal_name: str,
        *,
        limit: int = 10,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        descending: bool = True,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> List[Tuple[Vertex, float]]:
        """Rank concepts by continuous-time decayed signal value."""
        return await self.store.get_top_concepts_by_signal(
            signal_name,
            limit=limit,
            min_value=min_value,
            max_value=max_value,
            descending=descending,
            space=space,
            now=now,
        )

    async def get_top_documents_by_signal(
        self,
        signal_name: str,
        *,
        limit: int = 10,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        descending: bool = True,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> List[Tuple[Vertex, float]]:
        """Rank document chunks by continuous-time decayed signal value."""
        return await self.store.get_top_documents_by_signal(
            signal_name,
            limit=limit,
            min_value=min_value,
            max_value=max_value,
            descending=descending,
            space=space,
            now=now,
        )

    async def get_top_relations_by_signal(
        self,
        signal_name: str,
        *,
        limit: int = 10,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        descending: bool = True,
        from_entity: Optional[Union[str, int]] = None,
        to_entity: Optional[Union[str, int]] = None,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> List[Tuple[Edge, float]]:
        """Rank relations by continuous-time decayed signal value."""
        return await self.store.get_top_relations_by_signal(
            signal_name,
            limit=limit,
            min_value=min_value,
            max_value=max_value,
            descending=descending,
            from_entity=from_entity,
            to_entity=to_entity,
            space=space,
            now=now,
        )

    async def infer_entity_signal(
        self,
        entity_id_or_name: Union[str, int],
        signal_name: str,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> InferredSignal:
        """Infer an entity's signal from its direct signal plus active neighborhood."""
        return await self.store.infer_entity_signal(
            entity_id_or_name,
            signal_name,
            spec=spec,
            policy=policy,
            space=space,
            now=now,
        )

    async def infer_entity_signals(
        self,
        entity_id_or_name: Union[str, int],
        *,
        signal_names: Optional[Sequence[str]] = None,
        policy: Optional[RipplePolicy] = None,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, InferredSignal]:
        """Infer all (or selected) property signals on an entity."""
        return await self.store.infer_entity_signals(
            entity_id_or_name,
            signal_names=signal_names,
            policy=policy,
            space=space,
            now=now,
        )

    async def infer_relation_signal(
        self,
        from_entity: Union[str, int],
        to_entity: Union[str, int],
        signal_name: str,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> InferredSignal:
        """Infer a signal between two entities even when no direct relation exists."""
        return await self.store.infer_relation_signal(
            from_entity,
            to_entity,
            signal_name,
            spec=spec,
            policy=policy,
            space=space,
            now=now,
        )

    async def infer_relations_for_entity(
        self,
        from_entity: Union[str, int],
        signal_name: str,
        *,
        limit: int = 10,
        exclude_existing: bool = True,
        min_value: Optional[float] = None,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> List[InferredSignal]:
        """Recommend top target entities for *from_entity* by inferring relation signals."""
        return await self.store.infer_relations_for_entity(
            from_entity,
            signal_name,
            limit=limit,
            exclude_existing=exclude_existing,
            min_value=min_value,
            spec=spec,
            policy=policy,
            space=space,
            now=now,
        )

    # --------------------------------- Domain-Scoped Transferable Trust layer

    async def build_domain_transfer_graph(
        self,
        *,
        space: Optional[str] = None,
        include_embeddings: bool = True,
        domain_stakes: Optional[Mapping[str, str]] = None,
        embedding_threshold: Optional[float] = None,
        hierarchy_decay: Optional[float] = None,
        base_graph: Optional[DomainTransferGraph] = None,
    ) -> DomainTransferGraph:
        """Build a ``DomainTransferGraph`` automatically from stored Concepts, DAG edges, and OntologySpec."""
        return await self.store.build_domain_transfer_graph(
            space=space,
            include_embeddings=include_embeddings,
            domain_stakes=domain_stakes,
            embedding_threshold=embedding_threshold,
            hierarchy_decay=hierarchy_decay,
            base_graph=base_graph,
        )

    async def infer_domain_trust(
        self,
        target_id_or_name: Union[str, int],
        domain: str,
        *,
        kind: str = "entity",
        transfer_graph: Optional[DomainTransferGraph] = None,
        endorsement_predicates: Sequence[str] = DEFAULT_ENDORSEMENT_PREDICATES,
        max_hops: Optional[int] = None,
        hop_decay: Optional[float] = None,
        domain_stakes: Optional[Mapping[str, str]] = None,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> DomainTrustReading:
        """Infer orthogonal integrity and domain-scoped competence trust at read time."""
        return await self.store.infer_domain_trust(
            target_id_or_name,
            domain,
            kind=kind,
            transfer_graph=transfer_graph,
            endorsement_predicates=endorsement_predicates,
            max_hops=max_hops,
            hop_decay=hop_decay,
            domain_stakes=domain_stakes,
            space=space,
            now=now,
        )

    # --------------------------------------- Predicted vs. Actual Value layer

    async def predict_value(
        self,
        target_id_or_name: Union[str, int],
        *,
        kind: str = "entity",
        context: Optional[str] = None,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
        knn_k: int = DEFAULT_KNN_K,
        w_source: float = DEFAULT_W_SOURCE,
        w_concept_graph: float = DEFAULT_W_CONCEPT_GRAPH,
        w_knn: float = DEFAULT_W_KNN,
        prior_precision: float = DEFAULT_PRIOR_PRECISION,
        prior_mean: Optional[float] = None,
        use_empirical_bayes_prior: Optional[bool] = None,
        domain_transfer_graph: Optional[DomainTransferGraph] = None,
        use_domain_transfer: Optional[bool] = None,
        endorsement_predicates: Sequence[str] = DEFAULT_ENDORSEMENT_PREDICATES,
        domain_max_hops: Optional[int] = None,
        domain_hop_decay: Optional[float] = None,
    ) -> ValuePrediction:
        """Deterministically predict value ``V_hat`` (zero LLM calls) with attribution and uncertainty."""
        return await self.store.predict_value(
            target_id_or_name,
            kind=kind,
            context=context,
            space=space,
            now=now,
            knn_k=knn_k,
            w_source=w_source,
            w_concept_graph=w_concept_graph,
            w_knn=w_knn,
            prior_precision=prior_precision,
            prior_mean=prior_mean,
            use_empirical_bayes_prior=use_empirical_bayes_prior,
            domain_transfer_graph=domain_transfer_graph,
            use_domain_transfer=use_domain_transfer,
            endorsement_predicates=endorsement_predicates,
            domain_max_hops=domain_max_hops,
            domain_hop_decay=domain_hop_decay,
        )

    async def record_outcome(
        self,
        target_id_or_name: Union[str, int],
        actual_value: Optional[float],
        *,
        kind: str = "entity",
        context: Optional[str] = None,
        outcome_kind: str = "explicit",
        weight: Optional[float] = None,
        backpropagate: bool = True,
        learning_rate: Optional[float] = None,
        baseline_spillover: Optional[float] = None,
        exclude_shared_hubs: bool = True,
        exclude_ids: Optional[Sequence[Union[str, int, Tuple[str, Union[str, int]]]]] = None,
        scale: str = "signed",
        space: Optional[str] = None,
        observed_at: Optional[datetime] = None,
        metadata: Optional[Dict[str, Any]] = None,
        domain_transfer_graph: Optional[DomainTransferGraph] = None,
        use_domain_transfer: Optional[bool] = None,
        damp_empirical_affinity: bool = True,
        empirical_damping: float = 0.5,
    ) -> OutcomeReceipt:
        """Record an experienced outcome and backpropagate prediction-error credit."""
        return await self.store.record_outcome(
            target_id_or_name,
            actual_value,
            kind=kind,
            context=context,
            outcome_kind=outcome_kind,
            weight=weight,
            backpropagate=backpropagate,
            learning_rate=learning_rate,
            baseline_spillover=baseline_spillover,
            exclude_shared_hubs=exclude_shared_hubs,
            exclude_ids=exclude_ids,
            scale=scale,
            space=space,
            observed_at=observed_at,
            metadata=metadata,
            domain_transfer_graph=domain_transfer_graph,
            use_domain_transfer=use_domain_transfer,
            damp_empirical_affinity=damp_empirical_affinity,
            empirical_damping=empirical_damping,
        )

    async def get_outcome_history(
        self,
        target_id_or_name: Union[str, int],
        *,
        kind: str = "entity",
        context: Optional[str] = None,
        space: Optional[str] = None,
        limit: int = 50,
    ) -> List[OutcomeEvent]:
        """Return immutable append-only outcome history for a target (newest first)."""
        return await self.store.get_outcome_history(
            target_id_or_name,
            kind=kind,
            context=context,
            space=space,
            limit=limit,
        )

    async def value_calibration_stats(
        self,
        *,
        context: Optional[str] = None,
        target_table: Optional[str] = None,
        space: Optional[str] = None,
        window_days: Optional[float] = None,
        now: Optional[datetime] = None,
    ) -> CalibrationStats:
        """Inspect prediction accuracy (MAE, RMSE, bias, early-vs-late MAE curve)."""
        return await self.store.value_calibration_stats(
            context=context,
            target_table=target_table,
            space=space,
            window_days=window_days,
            now=now,
        )
    # ---------------------------------------- opt-in Probabilistic Graph Model

    def _edge_passes_temporal_for_pgm(self, edge: Edge, p: QueryParam) -> bool:
        """Apply exact bi-temporal (as_of, as_believed_at, supersession, dormancy) checks."""
        payload = edge.payload if isinstance(edge.payload, dict) else {}
        if payload.get("dormant_since"):
            return False
        include_superseded = (
            p.include_superseded
            if p.include_superseded is not None
            else self.config.include_superseded
        )
        valid_from = payload.get("valid_from")
        valid_to = payload.get("valid_to")
        t_created = payload.get("t_created")
        t_expired = payload.get("t_expired")
        superseded_by = payload.get("superseded_by")

        if p.as_believed_at:
            if p.as_of and not _valid_at(valid_from, valid_to, p.as_of):
                return False
            if include_superseded:
                if t_created and t_created > p.as_believed_at:
                    return False
            else:
                if superseded_by and t_expired is None:
                    return False
                if not _known_at(t_created, t_expired, p.as_believed_at):
                    return False
            return True
        if p.as_of:
            if not _valid_at(valid_from, valid_to, p.as_of):
                return False
            if superseded_by and not include_superseded:
                has_stated_validity = valid_from is not None or valid_to is not None
                if not has_stated_validity:
                    return False
            return True
        if superseded_by and not include_superseded:
            return False
        return True

    async def _collect_pgm_sources_and_signals(
        self,
        edges: Sequence[Edge],
        *,
        doc_vertices_map: Optional[Dict[str, Vertex]] = None,
        space: Optional[str] = None,
        as_believed_at: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Tuple[Dict[str, List[str]], Dict[str, float], Dict[str, float]]:
        """Resolve bi-temporally safe ``edge_doc_keys`` and live ``trust(t)`` signals."""
        cutoff = _parse_instant(as_believed_at) if as_believed_at else None
        sig_now = now or datetime.now(timezone.utc)
        enable_sig = bool(self.config.enable_signals)

        chunk_ids_needed: Set[str] = set()
        for e in edges:
            payload = e.payload if isinstance(e.payload, dict) else {}
            for src in payload.get("sources") or ():
                if src is not None:
                    chunk_ids_needed.add(str(src))

        if doc_vertices_map is None:
            docs_list = (
                await self.store.get_documents_by_ids_for_pgm(
                    list(chunk_ids_needed),
                    space=space,
                )
                if chunk_ids_needed
                else []
            )
            doc_by_id: Dict[str, Vertex] = {str(v.id): v for v in docs_list}
        else:
            doc_by_id = doc_vertices_map

        # Filter active, non-tombstoned, temporally-known source chunks and compute doc trust.
        valid_chunk_to_doc_key: Dict[str, str] = {}
        doc_trust_accum: Dict[str, List[float]] = {}
        for cid, doc_v in doc_by_id.items():
            payload = doc_v.payload if isinstance(doc_v.payload, dict) else {}
            if payload.get("tombstoned_at") or payload.get("tombstoned"):
                continue
            if cutoff is not None and not _created_at_or_before(doc_v, cutoff):
                continue
            dk = payload.get("doc_key")
            if not dk:
                continue
            dk_str = str(dk)
            valid_chunk_to_doc_key[cid] = dk_str
            if enable_sig and doc_v.signals and "trust" in doc_v.signals:
                val = evaluate_signal_channel(doc_v.signals, "trust", now=sig_now).value
                if abs(val) > 1e-6:
                    doc_trust_accum.setdefault(dk_str, []).append(val)

        doc_trust_signals: Dict[str, float] = {
            dk: (sum(vals) / len(vals)) for dk, vals in doc_trust_accum.items() if vals
        }

        edge_doc_keys: Dict[str, List[str]] = {}
        edge_trust_signals: Dict[str, float] = {}
        for e in edges:
            eid = str(e.id)
            payload = e.payload if isinstance(e.payload, dict) else {}
            dks: Set[str] = set()
            for src in payload.get("sources") or ():
                dk = valid_chunk_to_doc_key.get(str(src))
                if dk:
                    dks.add(dk)
            edge_doc_keys[eid] = sorted(dks)
            if enable_sig and e.signals and "trust" in e.signals:
                ev = evaluate_signal_channel(e.signals, "trust", now=sig_now).value
                if abs(ev) > 1e-6:
                    edge_trust_signals[eid] = ev

        return edge_doc_keys, doc_trust_signals, edge_trust_signals

    async def _load_pgm_ontology_and_concepts(
        self,
        *,
        target_space: str,
        entity_ids: Optional[Sequence[str]],
        include_concepts: bool,
    ) -> Tuple[Optional[OntologySpec], List[Edge], List[Edge], List[Edge], Dict[str, str]]:
        """Load persisted OntologySpec and optional concept hierarchy/disjointness edges."""
        try:
            onto = await self.store.get_ontology_spec(space=target_space)
        except Exception:
            onto = None

        if not include_concepts:
            return onto, [], [], [], {}

        try:
            hier = await self.store.get_concept_hierarchy_edges(space=target_space)
            assoc = await self.store.get_concept_association_edges(space=target_space)
            ground = await self.store.get_entity_concept_edges_for_pgm(
                entity_ids=entity_ids,
                space=target_space,
            )
            concepts = await self.store.list_concepts(space=target_space)
            name_to_id: Dict[str, str] = {}
            for c in concepts:
                if c.id is None:
                    continue
                cname = (c.payload or {}).get("name") if hasattr(c, "payload") else getattr(c, "name", None)
                if cname:
                    name_to_id[str(cname)] = str(c.id)
            return onto, hier, assoc, ground, name_to_id
        except Exception:
            return onto, [], [], [], {}

    async def _apply_query_time_pgm(
        self,
        graph_triples: List[Dict[str, Any]],
        *,
        p: QueryParam,
        target_space: str,
        now: datetime,
    ) -> Dict[str, Any]:
        """Run lazy bi-temporal-safe query-time subgraph BP and attach belief fields."""
        if not graph_triples:
            return {
                "converged": True,
                "iterations": 0,
                "max_delta": 0.0,
                "elapsed_ms": 0.0,
                "num_variables": 0,
                "num_factors": 0,
                "source_reliabilities": {},
            }

        retrieved_eids: List[str] = []
        retrieved_eid_set: Set[str] = set()
        subject_ids: List[str] = []
        seen_subjs: Set[str] = set()
        for tr in graph_triples:
            if tr.get("edge_id") is not None:
                eid = str(tr["edge_id"])
                if eid not in retrieved_eid_set:
                    retrieved_eid_set.add(eid)
                    retrieved_eids.append(eid)
            if tr.get("src_key") is not None:
                sk = str(tr["src_key"])
                if sk not in seen_subjs:
                    seen_subjs.add(sk)
                    subject_ids.append(sk)

        # Fetch outgoing edges on retrieved subjects in one indexed batch query to
        # capture competing functional mutex siblings, exclusive-group competitors,
        # opposite-polarity assertions, and source-linked claims on those subjects.
        subj_edges = (
            await self.store.get_edges_for_subjects(
                subject_ids,
                space=target_space,
                limit=200,
            )
            if subject_ids
            else []
        )
        edge_by_id: Dict[str, Edge] = {str(e.id): e for e in subj_edges}
        missing_eids = [eid for eid in retrieved_eids if eid not in edge_by_id]
        if missing_eids:
            extra_edges = await self.store.get_edges_by_ids_for_pgm(
                missing_eids,
                space=target_space,
            )
            for e in extra_edges:
                edge_by_id[str(e.id)] = e

        # Enforce strict bi-temporal safety on every edge entering the subgraph.
        candidate_edges: List[Edge] = []
        for eid in retrieved_eids:
            e = edge_by_id.get(eid)
            if e is not None and self._edge_passes_temporal_for_pgm(e, p):
                candidate_edges.append(e)
        cand_set = {str(e.id) for e in candidate_edges}

        # Cap total subgraph size (<= 120 edges) to keep query-time BP well under 15 ms.
        for e in subj_edges:
            if len(candidate_edges) >= 120:
                break
            eid = str(e.id)
            if eid in cand_set:
                continue
            if self._edge_passes_temporal_for_pgm(e, p):
                candidate_edges.append(e)
                cand_set.add(eid)

        edge_doc_keys, doc_trust_signals, edge_trust_signals = (
            await self._collect_pgm_sources_and_signals(
                candidate_edges,
                space=target_space,
                as_believed_at=p.as_believed_at,
                now=now,
            )
        )

        use_concepts_eff = (
            bool(p.use_concepts) if p.use_concepts is not None else bool(self.config.use_concepts)
        )
        ent_ids_sub = list({str(e.from_id) for e in candidate_edges} | {str(e.to_id) for e in candidate_edges})
        onto, hier, assoc, ground, name_to_id = await self._load_pgm_ontology_and_concepts(
            target_space=target_space,
            entity_ids=ent_ids_sub,
            include_concepts=use_concepts_eff,
        )

        compiled = compile_rag_factor_graph(
            candidate_edges,
            edge_doc_keys,
            doc_trust_signals=doc_trust_signals,
            edge_trust_signals=edge_trust_signals,
            functional_predicates=self.config.functional_predicates,
            exclusive_predicate_groups=self.config.exclusive_predicate_groups,
            ontology_spec=onto,
            concept_hierarchy_edges=hier,
            concept_association_edges=assoc,
            entity_concept_edges=ground,
            concept_name_to_id=name_to_id,
            mutex_epsilon=self.config.pgm_mutex_epsilon,
        )

        resolved_evidence = resolve_evidence_map(p.pgm_evidence, compiled)
        report = solve_factor_graph(
            compiled.graph,
            evidence=resolved_evidence,
            damping=self.config.pgm_damping,
            max_iter=self.config.pgm_max_iter,
        )

        source_rel_summary: Dict[str, float] = {}
        for dk, svid in compiled.source_var_ids.items():
            sb = report.beliefs.get(svid)
            if sb is not None and sb.expected_value is not None:
                source_rel_summary[dk] = round(float(sb.expected_value), 6)

        for tr in graph_triples:
            eid = str(tr["edge_id"]) if tr.get("edge_id") is not None else ""
            fvid = compiled.edge_var_ids.get(eid)
            b = report.beliefs.get(fvid) if fvid else None
            if b is None:
                continue
            p_true = float(b.p_true if b.p_true is not None else 0.5)
            tr["posterior_prob"] = round(p_true, 6)
            tr["entropy_bits"] = round(float(b.entropy_bits), 6)
            tr["conflict_score"] = round(float(b.conflict_score), 6)
            tr["pgm_var_id"] = fvid
            tr["source_reliabilities"] = {
                dk: source_rel_summary[dk]
                for dk in compiled.edge_doc_keys.get(eid, [])
                if dk in source_rel_summary
            }

        min_post = (
            p.min_posterior_prob
            if p.min_posterior_prob is not None
            else self.config.pgm_min_posterior
        )
        if min_post is not None:
            floor = float(min_post)
            graph_triples[:] = [
                tr for tr in graph_triples if tr.get("posterior_prob", 1.0) >= floor
            ]

        return {
            "converged": report.converged,
            "iterations": report.iterations,
            "max_delta": round(float(report.max_delta), 8),
            "elapsed_ms": round(float(report.elapsed_ms), 3),
            "num_variables": report.num_variables,
            "num_factors": report.num_factors,
            "source_reliabilities": source_rel_summary,
        }

    async def compile_space_factor_graph(
        self,
        space: Optional[str] = None,
        *,
        include_superseded: bool = False,
        include_concepts: Optional[bool] = None,
        domain_transfer_graph: Optional[DomainTransferGraph] = None,
        edge_domains: Optional[Mapping[str, str]] = None,
        use_domain_transfer: bool = False,
        domain_coupling_strength: float = DEFAULT_DOMAIN_COUPLING_STRENGTH,
    ) -> CompiledRAGFactorGraph:
        """Compile all active relations, sources, signals, and ontology rules in a space."""
        target_space = space or self.config.space or "default"
        all_edges = await self.store.get_all_relations_for_pgm(space=target_space)
        active_edges: List[Edge] = []
        for e in all_edges:
            payload = e.payload if isinstance(e.payload, dict) else {}
            if payload.get("dormant_since"):
                continue
            if not include_superseded and payload.get("superseded_by"):
                continue
            active_edges.append(e)

        all_docs = await self.store.get_all_documents_for_pgm(space=target_space)
        doc_by_id = {str(v.id): v for v in all_docs}
        edge_doc_keys, doc_trust_signals, edge_trust_signals = (
            await self._collect_pgm_sources_and_signals(
                active_edges,
                doc_vertices_map=doc_by_id,
                space=target_space,
            )
        )

        use_concepts_eff = (
            bool(include_concepts)
            if include_concepts is not None
            else bool(self.config.use_concepts)
        )
        onto, hier, assoc, ground, name_to_id = await self._load_pgm_ontology_and_concepts(
            target_space=target_space,
            entity_ids=None,
            include_concepts=use_concepts_eff,
        )

        active_dtg = domain_transfer_graph
        if active_dtg is None and use_domain_transfer:
            active_dtg = await self.store.build_domain_transfer_graph(space=target_space)

        doc_domain_comp: Optional[Dict[Tuple[str, str], float]] = None
        if active_dtg is not None and self.config.enable_signals:
            comp_accum: Dict[Tuple[str, str], List[float]] = {}
            sig_now = datetime.now(timezone.utc)
            for doc_v in all_docs:
                payload = doc_v.payload if isinstance(doc_v.payload, dict) else {}
                if payload.get("tombstoned_at") or payload.get("tombstoned"):
                    continue
                dk = payload.get("doc_key")
                if not dk or not doc_v.signals:
                    continue
                readings = extract_domain_credit_readings(
                    doc_v.signals, now=sig_now, transfer_graph=active_dtg
                )
                for dom_k, (val, _z, _ch) in readings.items():
                    comp_accum.setdefault((str(dk), dom_k), []).append(val)
            if comp_accum:
                doc_domain_comp = {
                    k: (sum(vals) / len(vals)) for k, vals in comp_accum.items() if vals
                }

        return compile_rag_factor_graph(
            active_edges,
            edge_doc_keys,
            doc_trust_signals=doc_trust_signals,
            edge_trust_signals=edge_trust_signals,
            functional_predicates=self.config.functional_predicates,
            exclusive_predicate_groups=self.config.exclusive_predicate_groups,
            ontology_spec=onto,
            concept_hierarchy_edges=hier,
            concept_association_edges=assoc,
            entity_concept_edges=ground,
            concept_name_to_id=name_to_id,
            mutex_epsilon=self.config.pgm_mutex_epsilon,
            domain_transfer_graph=active_dtg,
            edge_domains=edge_domains,
            doc_domain_competence=doc_domain_comp,
            domain_coupling_strength=domain_coupling_strength,
        )

    async def solve_beliefs(
        self,
        space: Optional[str] = None,
        *,
        evidence: Optional[Dict[str, str]] = None,
        include_superseded: bool = False,
        include_concepts: Optional[bool] = None,
        domain_transfer_graph: Optional[DomainTransferGraph] = None,
        edge_domains: Optional[Mapping[str, str]] = None,
        use_domain_transfer: bool = False,
        domain_coupling_strength: float = DEFAULT_DOMAIN_COUPLING_STRENGTH,
    ) -> SolveReport:
        """Compile the full space Factor Graph, run BP, and persist converged marginals.

        Requires ``RAGConfig(enable_pgm=True)``. Persists results strictly scoped
        to ``(realm, space)`` via ``post-graph``'s ``solve_and_persist_beliefs``.
        """
        target_space = space or self.config.space or "default"
        compiled = await self.compile_space_factor_graph(
            space=target_space,
            include_superseded=include_superseded,
            include_concepts=include_concepts,
            domain_transfer_graph=domain_transfer_graph,
            edge_domains=edge_domains,
            use_domain_transfer=use_domain_transfer,
            domain_coupling_strength=domain_coupling_strength,
        )
        resolved_evidence = resolve_evidence_map(evidence, compiled)
        return await self.store.solve_and_persist_beliefs(
            compiled.graph,
            space=target_space,
            evidence=resolved_evidence,
            damping=self.config.pgm_damping,
            max_iter=self.config.pgm_max_iter,
        )

    async def most_uncertain_facts(
        self,
        limit: int = 20,
        *,
        space: Optional[str] = None,
        min_conflict: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Surface highest-entropy / highest-conflict persisted claims for human review."""
        target_space = space or self.config.space or "default"
        beliefs = await self.store.get_most_uncertain_beliefs(
            space=target_space,
            target_table="relations",
            kind="fact",
            limit=limit,
            min_conflict=min_conflict,
        )
        return await self.store.enrich_fact_beliefs(beliefs, space=target_space)

    async def get_source_reliability(
        self,
        doc_key: Optional[str] = None,
        *,
        space: Optional[str] = None,
    ) -> Union[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        """Return inferred latent reliability ``E[R_d]`` and entropy per source document."""
        target_space = space or self.config.space or "default"
        var_ids = [source_var_id(doc_key)] if doc_key is not None else None
        beliefs = await self.store.get_persisted_beliefs(
            var_ids=var_ids,
            space=target_space,
            target_table="documents",
            kind="source_reliability",
        )
        items: List[Dict[str, Any]] = []
        for b in beliefs:
            dk = b.target_id or parse_source_doc_key(b.var_id) or b.var_id
            items.append(
                {
                    "doc_key": dk,
                    "var_id": b.var_id,
                    "expected_reliability": round(float(b.expected_value), 6)
                    if b.expected_value is not None
                    else None,
                    "probs": {k: round(float(v), 6) for k, v in b.probs.items()},
                    "entropy_bits": round(float(b.entropy_bits), 6),
                    "conflict_score": round(float(b.conflict_score), 6),
                    "solved_at": b.solved_at.isoformat() if b.solved_at else None,
                }
            )
        if doc_key is not None:
            return items[0] if items else None
        items.sort(
            key=lambda x: (
                -(x["expected_reliability"] if x["expected_reliability"] is not None else -1.0),
                x["doc_key"],
            )
        )
        return items

    async def query_conditional(
        self,
        question: str,
        evidence: Dict[str, str],
        param: Optional[QueryParam] = None,
    ) -> Union[Dict[str, Any], Any]:
        """Run a counterfactual conditional query ``P(claims | evidence)`` over the retrieved subgraph."""
        base_param = param if param is not None else QueryParam()
        cond_param = _dc_replace(
            base_param,
            use_pgm=True,
            pgm_evidence=dict(evidence),
        )
        return await self.query(question, param=cond_param)

    # ------------------------------------------ opt-in Bayesian Decision Layer

    async def decide(
        self,
        target_id_or_name: Union[str, int],
        *,
        kind: str = "entity",
        domain: Optional[str] = None,
        stakes: Optional[str] = None,
        space: Optional[str] = None,
        transfer_graph: Optional[DomainTransferGraph] = None,
        loss_matrices: Optional[Mapping[str, StakesLossMatrix]] = None,
        use_pgm: Optional[bool] = None,
        use_value_learning: Optional[bool] = None,
        use_domain_transfer: Optional[bool] = None,
        now: Optional[datetime] = None,
    ) -> DecisionVerdict:
        """Compute Bayes-optimal ``ACT`` / ``VERIFY`` / ``ABSTAIN`` verdict for a stored target."""
        return await self.store.decide(
            target_id_or_name,
            kind=kind,
            domain=domain,
            stakes=stakes,
            space=space,
            transfer_graph=transfer_graph,
            loss_matrices=loss_matrices,
            use_pgm=use_pgm,
            use_value_learning=use_value_learning,
            use_domain_transfer=use_domain_transfer,
            now=now,
        )

    async def plan_verifications(
        self,
        *,
        candidates: Optional[Sequence[Union[str, int, Tuple[Union[str, int], str], Mapping[str, Any]]]] = None,
        domain: Optional[str] = None,
        stakes: Optional[str] = None,
        budget: int = 5,
        space: Optional[str] = None,
        transfer_graph: Optional[DomainTransferGraph] = None,
        loss_matrices: Optional[Mapping[str, StakesLossMatrix]] = None,
        include_zero_voi: bool = False,
        use_pgm: Optional[bool] = None,
        use_value_learning: Optional[bool] = None,
        use_domain_transfer: Optional[bool] = None,
        now: Optional[datetime] = None,
    ) -> List[DecisionVerdict]:
        """Rank candidates or top uncertain persisted PGM facts by net Value of Information."""
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
            raise ValueError(f"budget must be an integer >= 0, got {budget!r}.")
        if budget == 0:
            return []

        if candidates is not None:
            return await self.store.plan_verifications(
                candidates=candidates,
                domain=domain,
                stakes=stakes,
                budget=budget,
                space=space,
                transfer_graph=transfer_graph,
                loss_matrices=loss_matrices,
                include_zero_voi=include_zero_voi,
                use_pgm=use_pgm,
                use_value_learning=use_value_learning,
                use_domain_transfer=use_domain_transfer,
                now=now,
            )

        facts = await self.most_uncertain_facts(
            limit=max(20, budget * 4),
            space=space,
        )
        eff_pgm = True if use_pgm is None else use_pgm
        verdicts: List[DecisionVerdict] = []
        for fact in facts:
            eid = fact.get("edge_id")
            if not eid:
                continue
            verdict = await self.decide(
                eid,
                kind="relation",
                domain=domain,
                stakes=stakes,
                space=space,
                transfer_graph=transfer_graph,
                loss_matrices=loss_matrices,
                use_pgm=eff_pgm,
                use_value_learning=use_value_learning,
                use_domain_transfer=use_domain_transfer,
                now=now,
            )
            verdicts.append(verdict)

        if not include_zero_voi:
            verdicts = [v for v in verdicts if v.net_voi > 0.0]
        verdicts.sort(key=lambda v: (-v.net_voi, -v.evpi, v.item_id))
        return verdicts[:budget]
