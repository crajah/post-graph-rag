"""Graph Store implementation wrapping post-graph and pgvector."""
import asyncio
import dataclasses
import json
import logging
import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from post_graph import (
    RESERVED_SPACE_ALL,
    AsyncPostGraph,
    BeliefResult,
    CyclicReferenceError,
    Edge,
    FactorGraph,
    SolveReport,
    TableNotFoundError,
    Vertex,
    WireBytesCallback,
    is_concurrent_creation,
)

from post_graph_rag.config import RAGConfig, _validate_sync_callback
from post_graph_rag.decision import (
    DecisionInput,
    DecisionVerdict,
    StakesLossMatrix,
    evaluate_decision,
)
from post_graph_rag.domain_trust import (
    DEFAULT_ENDORSEMENT_PREDICATES,
    VALID_DOMAIN_STAKES,
    DomainTransferGraph,
    DomainTrustReading,
    build_domain_transfer_graph_from_records,
    collect_transferred_source_domains,
    evaluate_domain_trust,
    merge_chunk_signals,
    normalize_domain_name,
)
from post_graph_rag.errors import SchemaError
from post_graph_rag.extractor import date_sort_key, normalise_predicate
from post_graph_rag.models import (
    COMMUNITY_CONCEPT_RELATIONS,
    CONCEPT_ASSOCIATION_RELATIONS,
    CONCEPT_HIERARCHY_RELATIONS,
    CONCEPT_REALM_SPACE,
    ENTITY_CONCEPT_RELATIONS,
    RELATION_CONCEPT_RELATIONS,
    Concept,
    ConceptDossier,
    ConceptSlot,
    ConceptTelemetry,
    DocumentMetadata,
    DocumentStats,
    OntologySpec,
)
from post_graph_rag.pgm import fact_var_id, source_var_id
from post_graph_rag.signals import (
    SIGNAL_VERTEX_TABLES,
    VALID_SIGNAL_SCOPES,
    InferredSignal,
    RipplePolicy,
    RippleReceipt,
    SignalSpec,
    build_default_rag_signal_specs,
    build_rag_ripple_policy,
    is_edge_active_for_ripple,
    with_excluded_entity_ids,
)
from post_graph_rag.value import (
    DEFAULT_KNN_K,
    DEFAULT_PRIOR_PRECISION,
    DEFAULT_W_CONCEPT_GRAPH,
    DEFAULT_W_KNN,
    DEFAULT_W_SOURCE,
    RECOMMENDER_PREDICATES,
    AttributionContributor,
    CalibrationStats,
    OutcomeEvent,
    OutcomeReceipt,
    ValuePrediction,
    aggregate_source_chunks_credit,
    build_rag_value_neighborhood_policy,
    combine_three_factor_prediction,
    evaluate_contributor_credit,
    normalize_value_context,
    resolve_actual_value,
    resolve_outcome_weight,
    resolve_target_table,
)

logger = logging.getLogger(__name__)

VERTEX_TABLES = ("documents", "entities", "communities", "concepts")

# A relation is withheld from retrieval when its provenance is gone. Kept as one
# SQL fragment rather than repeated per query: the defect this fixes was that
# each read path decided for itself, and most of them decided nothing. Anything
# returning relations composes this in unless the caller asks for dormant rows.
def _as_iso(value: Any) -> Optional[str]:
    """Normalise a timestamp column to ISO text, whatever the driver returned."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _not_dormant(alias: str = "") -> str:
    """SQL for "this relation is still current", optionally table-qualified."""
    prefix = f"{alias}." if alias else ""
    return f"({prefix}payload->>'dormant_since') IS NULL"

# Why a relation went dormant. The distinction is load-bearing on revival: a
# relation stranded because both its endpoint entities went dormant comes back
# when either endpoint is mentioned again, whereas one whose sources were
# withdrawn stays dormant until a document asserts it afresh.
DORMANT_SOURCES_WITHDRAWN = "sources_withdrawn"
DORMANT_ORPHANED_ENDPOINTS = "orphaned_endpoints"


def _utc_now() -> str:
    """Transaction-time stamp: when this system came to believe something.

    UTC and ISO-8601 so it sorts lexically, which is what the as-of-belief
    filter compares against without parsing.
    """
    return datetime.now(timezone.utc).isoformat()


def _parse_utc_datetime(value: Any) -> Optional[datetime]:
    """Parse an ISO-8601 string or datetime into a UTC-aware datetime, or None."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _entity_snapshot_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Extract the presentation fields captured in append-only entity history."""
    return {
        "name": payload.get("name") or "",
        "type": payload.get("type") or "",
        "description": payload.get("description") or "",
        "aliases": list(payload.get("aliases") or []),
    }


class RAGGraphStore:
    def __init__(
        self,
        config: RAGConfig,
        connection=None,
        *,
        on_wire_bytes: Optional[WireBytesCallback] = None,
        track_wire_bytes: bool = False,
    ):
        """The graph store, over its own pool or one the caller supplies.

        ``connection`` takes an asyncpg ``Connection`` or ``Pool``. Supplying
        one hands the caller everything this library decides about the
        database session, which is the only way to reach a schema this
        library's own credential may not reach.

        The case that motivated it: a tenant per PostgreSQL schema, where no
        single role is permitted ``USAGE`` on every tenant's schema -- that
        reach being the thing per-tenant schemas exist to remove. A worker
        connects as itself and assumes a per-tenant role for the work. The
        library cannot do that from a DSN, because the role is not a property
        of the connection string; it is a property of the request.

        With a ``Pool``, assume the role in asyncpg's ``setup`` callback,
        which runs on every acquisition::

            async def setup(conn):
                await conn.execute('SET ROLE "tenant_42"')

            pool = await asyncpg.create_pool(dsn, setup=setup)
            rag = GraphRAG(config, connection=pool)

        That reaches reads as well as writes. Most read paths here do not open
        a transaction, so a *transaction*-local role (``SET LOCAL ROLE``) set
        outside the library would not survive to them; a session-level
        ``SET ROLE`` on the acquired connection does, and asyncpg's own
        ``RESET ALL`` on release keeps it from outliving the acquisition.

        With a single ``Connection``, assume the role inside a transaction you
        open and hold for the call -- post-graph nests its own transactions as
        savepoints, so the role persists through them. A single connection is
        safe here because every database write goes through one sequential
        path; only embedding and extraction run concurrently.

        One grant is easy to miss. The role needs ``USAGE`` on the schema
        holding the ``vector`` extension as well as on its own realm, because
        pgvector's type lives there. Without it every vector read fails with
        ``type "vector" does not exist`` -- a message naming neither the
        privilege nor the schema that is missing. A database whose ``public``
        carries owner-only defaults, which is what ``CREATE DATABASE`` leaves
        on PostgreSQL 15 and later, gives a new role no ``USAGE`` on it, so
        this is the ordinary case rather than the exotic one::

            GRANT USAGE ON SCHEMA public TO "tenant_42";   -- where vector lives

        The caller keeps ownership: :meth:`close` closes only a pool this
        store created, never one passed in.
        """
        self.config = config
        self._owns_connection = connection is None
        effective_on_wire_bytes = (
            on_wire_bytes if on_wire_bytes is not None else config.on_wire_bytes
        )
        _validate_sync_callback(effective_on_wire_bytes, "on_wire_bytes")
        effective_track_wire_bytes = bool(track_wire_bytes or config.track_wire_bytes)
        if connection is not None:
            self.client = AsyncPostGraph(
                connection_or_pool=connection,
                schema_per_realm=config.schema_per_realm,
                enable_value_learning=config.enable_value_learning,
                enable_pgm=config.enable_pgm,
                on_wire_bytes=effective_on_wire_bytes,
                track_wire_bytes=effective_track_wire_bytes,
            )
        else:
            # Only pass what was set, so a caller who configured neither gets
            # asyncpg's own defaults rather than this module's idea of them.
            conn_kwargs: Dict[str, Any] = {}
            if config.statement_cache_size is not None:
                conn_kwargs["statement_cache_size"] = config.statement_cache_size
            if config.server_settings is not None:
                conn_kwargs["server_settings"] = dict(config.server_settings)
            self.client = AsyncPostGraph(
                dsn=config.db_uri,
                schema_per_realm=config.schema_per_realm,
                pool_min_size=config.pool_min_size,
                pool_max_size=config.pool_max_size,
                enable_value_learning=config.enable_value_learning,
                enable_pgm=config.enable_pgm,
                on_wire_bytes=effective_on_wire_bytes,
                track_wire_bytes=effective_track_wire_bytes,
                **conn_kwargs,
            )
        self.realm = config.realm
        self.space = config.space or "default"
        # Guards the lazily-built lexical index against concurrent first use.
        self._fts_index_ready = False
        self._fts_index_lock = asyncio.Lock()

    async def connect(self):
        """Open the pool, or accept the connection the caller supplied.

        post-graph's connect() is already a no-op once a connection is set, so
        this is safe either way; the branch is here to make the intent legible
        rather than incidental.
        """
        if self._owns_connection:
            await self.client.connect()

    async def close(self):
        """Close the pool this store opened. A supplied connection is left alone.

        Closing a caller's pool would be worse than the problem the injection
        solves: a shared pool torn down by a library that merely borrowed it.
        post-graph only closes a pool it created, and this will not ask it to.
        """
        if self._owns_connection:
            await self.client.close()

    # ------------------------------------------------------------------ schema

    async def initialize_schema(self):
        """Create graph tables for documents, entities, and relations with vector support.

        Failures are raised, not logged. A vertex table created without a working
        ``vector`` extension has no embedding column, which makes every subsequent
        similarity search return nothing — a failure mode that is invisible at
        write time and produces irrelevant answers at read time.
        """
        enable_sig = bool(self.config.enable_signals or self.config.enable_value_learning)
        for table in VERTEX_TABLES:
            try:
                v_kwargs: Dict[str, Any] = {
                    "realm": self.realm,
                    "vector_dim": self.config.embedding_dim,
                }
                if table == "concepts":
                    v_kwargs["promoted_keys"] = ("depth", "origin", "kind", "dirty")
                if enable_sig and table in SIGNAL_VERTEX_TABLES:
                    v_kwargs["signals"] = True
                await self.client.create_vertex_table(table, **v_kwargs)
            except Exception as e:
                raise SchemaError(
                    f"Failed to create vertex table '{table}' with vector_dim="
                    f"{self.config.embedding_dim}: {e}. Ensure the pgvector extension is "
                    f"available (CREATE EXTENSION IF NOT EXISTS vector;)."
                ) from e

        try:
            rel_kwargs: Dict[str, Any] = {
                "from_vertex_table": "entities",
                "to_vertex_table": "entities",
                "realm": self.realm,
                # Enabling this on a table created without it adds the column
                # and its index in place; rows written earlier keep a NULL
                # embedding until re-indexed, and edge search skips those.
                "vector_dim": self.config.embedding_dim if self.config.embed_relations else None,
            }
            if enable_sig:
                rel_kwargs["signals"] = True
            await self.client.create_edge_table("relations", **rel_kwargs)
            await self.client.create_edge_table(
                "doc_mentions",
                from_vertex_table="documents",
                to_vertex_table="entities",
                realm=self.realm,
                temporal_keys=(),
                history=False,
            )
            await self.client.create_edge_table(
                "community_members",
                from_vertex_table="communities",
                to_vertex_table="entities",
                realm=self.realm,
                temporal_keys=(),
                history=False,
            )
            # Hierarchy edges: parent community -> child community. Deleting a
            # community cascades these away with it, so clear_communities needs
            # no special handling for levels.
            await self.client.create_edge_table(
                "community_children",
                from_vertex_table="communities",
                to_vertex_table="communities",
                realm=self.realm,
                temporal_keys=(),
                history=False,
            )
            # Semantic concept overlay edge tables (all lean: no temporal columns
            # or _data shadow tables; post-graph FKs cascade edges automatically
            # when an endpoint vertex is deleted).
            ch_kwargs: Dict[str, Any] = {
                "from_vertex_table": "concepts",
                "to_vertex_table": "concepts",
                "realm": self.realm,
                "temporal_keys": (),
                "history": False,
            }
            if enable_sig:
                ch_kwargs["signals"] = True
            await self.client.create_edge_table("concept_hierarchy", **ch_kwargs)

            ca_kwargs: Dict[str, Any] = {
                "from_vertex_table": "concepts",
                "to_vertex_table": "concepts",
                "realm": self.realm,
                "temporal_keys": (),
                "history": False,
            }
            if enable_sig:
                ca_kwargs["signals"] = True
            await self.client.create_edge_table("concept_associations", **ca_kwargs)

            ec_kwargs: Dict[str, Any] = {
                "from_vertex_table": "entities",
                "to_vertex_table": "concepts",
                "realm": self.realm,
                "temporal_keys": (),
                "history": False,
            }
            if enable_sig:
                ec_kwargs["signals"] = True
            await self.client.create_edge_table("entity_concepts", **ec_kwargs)
            await self.client.create_edge_table(
                "relation_concepts",
                from_vertex_table="relations",
                to_vertex_table="concepts",
                realm=self.realm,
                temporal_keys=(),
                history=False,
            )
            await self.client.create_edge_table(
                "community_concepts",
                from_vertex_table="communities",
                to_vertex_table="concepts",
                realm=self.realm,
                temporal_keys=(),
                history=False,
            )
            # Promoted ontology specifications: lean non-temporal vertex table
            # with history=True so every promoted version is preserved automatically.
            await self.client.create_vertex_table(
                "ontology_specs",
                realm=self.realm,
                temporal_keys=(),
                history=True,
            )
        except Exception as e:
            raise SchemaError(f"Failed to create edge tables: {e}") from e

        if self.config.record_retrieval_events:
            # Coverage telemetry table: plain rows, no vector column. Created
            # only when the flag is on, so realms of non-telemetry users gain
            # nothing.
            await self.client.create_vertex_table(
                "retrieval_events",
                realm=self.realm,
                temporal_keys=(),
                history=False,
            )
            await self.client.create_payload_index("retrieval_events", realm=self.realm, key="ts")

        # Belief-time delta polls run range predicates over these payload
        # keys; the expression indexes make them index scans. Idempotent.
        for key in ("t_created", "t_expired"):
            await self.client.create_payload_index("relations", realm=self.realm, key=key)
        await self.client.create_payload_index("entities", realm=self.realm, key="dormant_since")
        await self.client.create_payload_index("concepts", realm=self.realm, key="dormant_since")
        # Relations carry the same flag and every relation read path now filters
        # on it, so it needs the same index. Expression indexes apply to
        # existing tables, so realms created before this gain it on next start.
        await self.client.create_payload_index("relations", realm=self.realm, key="dormant_since")

        if enable_sig:
            self.register_default_signal_specs()
        if self.config.enable_value_learning:
            await self.client.create_outcome_events_table(realm=self.realm)
            await self.client.create_payload_index("documents", realm=self.realm, key="source")
        await self._ensure_relation_sources_index()
        # Hierarchy level: numeric expression index matching the numeric cast
        # the level predicate compiles to. Expression indexes apply to
        # existing tables, so realms created before the hierarchy gain it too.
        await self.client.create_payload_index("communities", realm=self.realm,
                                               key="level", numeric=True)

        if self.config.lexical_search:
            # The lexical channel's GIN index, created here rather than on the
            # first query that needs it. CREATE INDEX requires ownership of the
            # table -- and PostgreSQL checks that *before* it evaluates IF NOT
            # EXISTS, so a role that does not own the tables cannot issue the
            # statement even when the index is already there. Nothing a
            # deployer does in advance makes a lazy CREATE safe for a
            # non-owner; only not issuing it does.
            #
            # A deployment that provisions as an owning role and then queries
            # as a restricted one -- the shape row-level security requires,
            # since an owner can turn RLS off -- therefore needs every index
            # it will ever need by the time initialize_schema returns.
            # Existing realms gain it by running initialize_schema again as
            # the owner, which is idempotent.
            await self._ensure_relation_fts_index()

        await self._verify_vector_columns()
        await self._ensure_entity_name_index()
        await self._ensure_concept_name_index()
        await self._verify_embedding_model_fingerprint()

        if self.config.owner_role:
            # Last, so everything above is included. A batch writer that is the
            # first session to reach a realm creates its tables and owns them,
            # which locks the owning role out of ALTER and stops pg_dump taking
            # ACCESS SHARE -- nightly backups then fail on tables the owner is
            # supposed to own. Handing over here closes that whether the realm
            # is new or was provisioned by a writer in an earlier release.
            #
            # Database-wide, not realm-scoped: see the post-graph method. With
            # one role owning objects beyond this realm, those go too.
            await self.client.reassign_owned_to(self.config.owner_role)

    async def _ensure_relation_sources_index(self):
        """GIN index over relation provenance, for the withdrawal predicate.

        Withdrawal tests ``payload->'sources' ?| $1`` on every document
        deletion. Without this the test is a sequential scan of the space,
        which is the cost the set-based rewrite was meant to remove.

        Best-effort: an index is an optimisation, and a deployment whose role
        cannot create one should still be able to delete a document.
        """
        table_ref = self.client._get_table_ref("relations", self.realm)
        try:
            await self.client._execute(
                f"CREATE INDEX IF NOT EXISTS idx_relations_payload_sources_gin "
                f"ON {table_ref} USING gin ((payload->'sources'))"
            )
        except Exception as e:
            if is_concurrent_creation(e):
                logger.debug("Relation sources index created concurrently.")
                return
            logger.warning("Could not create relation sources index: %s", e)

    async def _verify_vector_columns(self):
        """Assert every vertex table has an embedding column of the configured width.

        Catches the case where a table was previously created with a different
        ``embedding_dim`` (or before pgvector was installed) and would otherwise
        silently accept writes while failing every search.
        """
        for table in VERTEX_TABLES:
            table_ref = self.client._get_table_ref(table, self.realm)
            rows = await self.client._fetch(
                "SELECT format_type(a.atttypid, a.atttypmod) AS coltype "
                "FROM pg_attribute a "
                "WHERE a.attrelid = $1::regclass AND a.attname = 'embedding' "
                "AND NOT a.attisdropped",
                table_ref
            )
            if not rows:
                raise SchemaError(
                    f"Table '{table}' has no 'embedding' column. Vector search cannot work. "
                    f"This usually means the pgvector extension was unavailable when the "
                    f"table was created. Install pgvector, then drop and recreate the table."
                )
            coltype = rows[0]["coltype"]
            expected = f"vector({self.config.embedding_dim})"
            if coltype != expected:
                raise SchemaError(
                    f"Table '{table}' has embedding column of type '{coltype}' but "
                    f"RAGConfig.embedding_dim implies '{expected}'. Writes would fail or "
                    f"searches would return nothing. Align embedding_dim with the existing "
                    f"table, or recreate the table."
                )

    async def _ensure_entity_name_index(self):
        """Unique index backing entity resolution by canonical name.

        Entities are unique per (realm, space, lower(name)); this both enforces
        the invariant and makes the name lookup in :meth:`upsert_entity` an index hit.
        """
        table_ref = self.client._get_table_ref("entities", self.realm)
        index_name = f"{self.realm}_entities_name_uniq"
        try:
            await self.client._execute(
                f'CREATE UNIQUE INDEX IF NOT EXISTS "{index_name}" ON {table_ref} '
                f"(realm, space, lower(payload->>'name'))"
            )
        except Exception as e:
            # Replicas provisioning the same realm at once collide on pg_class:
            # IF NOT EXISTS checks the catalog and then creates, so more than
            # one can pass the check. Losing that race is not a failure -- the
            # index exists afterwards, which is the whole contract. A genuine
            # duplicate-rows conflict still raises, and must.
            if is_concurrent_creation(e):
                logger.debug("Entity name index %r created concurrently.", index_name)
                return
            raise SchemaError(
                f"Failed to create entity name uniqueness index: {e}. Existing duplicate "
                f"entity rows must be merged before entity resolution can be enforced."
            ) from e

    async def _ensure_concept_name_index(self):
        """Unique index backing concept resolution by canonical name per (realm, space)."""
        table_ref = self.client._get_table_ref("concepts", self.realm)
        index_name = f"{self.realm}_concepts_name_uniq"
        try:
            await self.client._execute(
                f'CREATE UNIQUE INDEX IF NOT EXISTS "{index_name}" ON {table_ref} '
                f"(realm, space, lower(payload->>'name'))"
            )
        except Exception as e:
            if is_concurrent_creation(e):
                logger.debug("Concept name index %r created concurrently.", index_name)
                return
            raise SchemaError(
                f"Failed to create concept name uniqueness index: {e}."
            ) from e

    async def _verify_embedding_model_fingerprint(self) -> None:
        """Guard against opening an existing realm under a different embedding model.

        `_verify_vector_columns` catches width mismatches, but two distinct
        models sharing a width (for example, two 384-d encoders) still occupy
        incompatible vector spaces. Recording the model fingerprint in
        `realm_metadata` turns silent retrieval corruption into an immediate
        SchemaError naming both models and the realm.
        """
        if not (self.config.enforce_embedding_model_match and self.config.embedding_model):
            return
        await self.client.create_vertex_table(
            "realm_metadata",
            realm=self.realm,
            temporal_keys=(),
            history=False,
        )
        existing = await self.client.find_vertices(
            "realm_metadata",
            realm=self.realm,
            space="_system",
            filters={"key": "embedding_fingerprint"},
            include_embedding=False,
        )
        fingerprint_payload = {
            "key": "embedding_fingerprint",
            "embedding_model": self.config.embedding_model,
            "embedding_dim": self.config.embedding_dim,
        }
        if existing:
            row = existing[0]
            existing_model = (row.payload or {}).get("embedding_model")
            if existing_model and existing_model != self.config.embedding_model:
                raise SchemaError(
                    f"Realm {self.realm!r} was initialized with embedding_model="
                    f"{existing_model!r}, but RAGConfig.embedding_model is "
                    f"{self.config.embedding_model!r}. Mixing vectors from different "
                    f"embedding models corrupts similarity search even when "
                    f"embedding_dim ({self.config.embedding_dim}) matches. Align "
                    f"embedding_model with {existing_model!r}, use a separate realm, "
                    f"or set enforce_embedding_model_match=False to override."
                )
            await self.client.upsert_vertex(
                "realm_metadata",
                realm=self.realm,
                vertex_id=row.id,
                space="_system",
                payload=fingerprint_payload,
            )
            return
        await self.client.upsert_vertex(
            "realm_metadata",
            realm=self.realm,
            space="_system",
            payload=fingerprint_payload,
        )


    async def reassign_owned_to(self, role: str) -> None:
        """Hand every object this store's role owns to *role*.

        A pass-through to :meth:`post_graph.AsyncPostGraph.reassign_owned_to`,
        for repairing a realm whose tables a subordinate writer created. Read
        that docstring first: the hand-over covers the whole database rather
        than this store's realm.

        :attr:`RAGConfig.owner_role` calls this at the end of
        :meth:`initialize_schema`, which is the version that keeps the
        invariant rather than restoring it once.
        """
        await self.client.reassign_owned_to(role)

    # --------------------------------------------------------------- documents

    async def add_document(self, text: str, embedding: List[float], metadata: Optional[Union[Dict[str, Any], DocumentMetadata]] = None, space: Optional[str] = None) -> Vertex:
        """Insert a document text chunk with embedding and structured metadata."""
        meta_dict = {}
        if isinstance(metadata, DocumentMetadata):
            meta_dict = metadata.to_dict()
        elif isinstance(metadata, dict):
            meta_dict = DocumentMetadata.from_dict(metadata).to_dict()

        target_space = space or meta_dict.get("space") or self.space
        payload = {"text": text, **meta_dict}
        return await self.client.add_vertex(
            "documents",
            realm=self.realm,
            space=target_space,
            payload=payload,
            embedding=embedding
        )

    # ------------------------------------------------------- document identity

    async def find_document_chunks(
        self,
        doc_key: str,
        space: Optional[str] = None,
        *,
        include_tombstoned: bool = False,
    ) -> List[Dict[str, Any]]:
        """Fetch the stored chunks for a document key, with their content hashes."""
        target_space = space or self.space
        table_ref = self.client._get_table_ref("documents", self.realm)
        tomb_clause = (
            ""
            if include_tombstoned
            else " AND (payload->>'tombstoned_at') IS NULL AND COALESCE((payload->>'tombstoned')::boolean, false) = false"
        )
        rows = await self.client._fetch(
            f"SELECT id, payload FROM {table_ref} "
            f"WHERE realm = $1 AND space = $2 AND payload->>'doc_key' = $3{tomb_clause} "
            f"ORDER BY (payload->>'paragraph')::int NULLS LAST, id",
            self.realm, target_space, doc_key,
        )
        out = []
        for r in rows:
            payload = r["payload"] if isinstance(r["payload"], dict) else json.loads(r["payload"])
            out.append({"id": str(r["id"]), "content_hash": payload.get("content_hash"), "payload": payload})
        return out

    async def delete_document_chunks(self, doc_key: str,
                                     space: Optional[str] = None,
                                     *, purge_audit: bool = False) -> Dict[str, int]:
        """Remove a document's chunks and their mention edges.

        Entities are never deleted here. One whose last mention disappears is
        marked dormant instead, so the graph keeps what it learned while no
        longer presenting it as current.

        ``purge_audit=True`` also removes the shadow audit rows for those
        chunks and mention edges, and adds ``audit_rows_purged`` to the
        receipt.

        It is off by default because for most corpora the audit trail is the
        point: a public reference shelf being re-indexed wants its history
        kept. It exists because for some content the trail is the problem.
        ``documents`` and ``doc_mentions`` are created audited, so every chunk
        of every document ever indexed is held twice more -- once under
        ``new_row`` from the INSERT and once under ``old_row`` from the DELETE
        -- with the chunk text and its embedding in both. Dropping the realm
        clears it, but that is everything a person has rather than the one
        document they asked to remove.

        This method is also the only place that can do it: by the time it
        returns, the ids it would need are gone from the live tables.

        The purge runs **after** the deletes, not before. Those DELETEs are
        themselves audited, so purging first would leave the row each one
        writes on its way out -- the copy with the full text under
        ``old_row``.

        Entity and relation audit rows are left alone. Entities are marked
        dormant rather than deleted, and both they and relations are shared:
        another document in the same space may have contributed the same
        assertion. Only ``documents`` and ``doc_mentions`` belong to this
        ``doc_key`` alone.
        """
        target_space = space or self.space
        chunks = await self.find_document_chunks(doc_key, space=target_space, include_tombstoned=True)
        if not chunks:
            empty = {"chunks": 0, "mentions": 0, "dormant": 0,
                     "relations_withdrawn": 0, "relations_orphaned": 0}
            if purge_audit:
                empty["audit_rows_purged"] = 0
            return empty

        chunk_ids = [int(c["id"]) for c in chunks]
        mentions_ref = self.client._get_table_ref("doc_mentions", self.realm)
        docs_ref = self.client._get_table_ref("documents", self.realm)

        touched = await self.client._fetch(
            f"SELECT DISTINCT to_id FROM {mentions_ref} WHERE realm = $1 AND from_id = ANY($2::bigint[])",
            self.realm, chunk_ids,
        )
        removed = await self.client._fetch(
            f"DELETE FROM {mentions_ref} WHERE realm = $1 AND from_id = ANY($2::bigint[]) RETURNING id",
            self.realm, chunk_ids,
        )
        await self.client._execute(
            f"DELETE FROM {docs_ref} WHERE realm = $1 AND id = ANY($2::bigint[])",
            self.realm, chunk_ids,
        )

        audit_rows_purged = 0
        if purge_audit:
            # After the DELETEs above, which are themselves audited: each one
            # writes a final old_row carrying the chunk text and its embedding,
            # so purging before them would leave exactly the copy the caller
            # asked to be rid of.
            mention_ids = [int(r["id"]) for r in removed]
            if mention_ids:
                audit_rows_purged += await self.client.purge_record_audit(
                    "doc_mentions", self.realm, mention_ids)
            audit_rows_purged += await self.client.purge_record_audit(
                "documents", self.realm, chunk_ids)

        withdrawn = await self._withdraw_relation_sources(chunk_ids, space=target_space)
        # Entity dormancy first: the orphaned-endpoint rule reads it, and running
        # it before the entities are marked would find every endpoint still live.
        counts = await self._refresh_dormancy(
            [str(t["to_id"]) for t in touched], space=target_space
        )
        try:
            await self.mark_concepts_dirty_for_items(
                entity_ids=[str(t["to_id"]) for t in touched],
                space=target_space,
                refresh_dormancy=True,
            )
        except Exception as e:
            logger.debug("Concept dirty refresh after document deletion skipped: %s", e)
        receipt = {"chunks": len(chunk_ids), "mentions": len(removed),
                   "dormant": counts["entities_dormant"],
                   "relations_withdrawn": withdrawn,
                   "relations_orphaned": counts["relations_orphaned"]}
        if purge_audit:
            receipt["audit_rows_purged"] = audit_rows_purged
        return receipt

    async def tombstone_document(
        self,
        doc_key: str,
        *,
        space: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> Dict[str, int]:
        """Soft-tombstone a document using strictly SELECT and UPDATE (zero DELETE).

        Designed for least-privilege PostgreSQL roles granted SELECT, INSERT, UPDATE
        without DELETE privilege:
        - Marks matching live document chunks with ``tombstoned=True`` and
          ``tombstoned_at=<utc_iso>`` (excluding them from vector search, mention
          expansion, and provenance resolution).
        - Withdraws those chunk IDs from ``relations.payload->'sources'`` via
          ``_withdraw_relation_sources`` (marking sole-source relations dormant).
        - Refreshes dormancy on affected entities and concepts (treating mentions
          from tombstoned documents as inactive).
        """
        target_space = space or self.space
        chunks = await self.find_document_chunks(
            doc_key, space=target_space, include_tombstoned=False
        )
        if not chunks:
            return {
                "chunks": 0,
                "mentions": 0,
                "dormant": 0,
                "relations_withdrawn": 0,
                "relations_orphaned": 0,
            }

        chunk_ids = [int(c["id"]) for c in chunks]
        mentions_ref = self.client._get_table_ref("doc_mentions", self.realm)
        docs_ref = self.client._get_table_ref("documents", self.realm)

        touched = await self.client._fetch(
            f"SELECT DISTINCT to_id FROM {mentions_ref} WHERE realm = $1 AND from_id = ANY($2::bigint[])",
            self.realm, chunk_ids,
        )

        patch: Dict[str, Any] = {
            "tombstoned": True,
            "tombstoned_at": _utc_now(),
        }
        if reason is not None:
            patch["tombstone_reason"] = str(reason)

        await self.client._execute(
            f"UPDATE {docs_ref} SET payload = payload || $1::jsonb "
            f"WHERE realm = $2 AND id = ANY($3::bigint[])",
            json.dumps(patch), self.realm, chunk_ids,
        )

        withdrawn = await self._withdraw_relation_sources(chunk_ids, space=target_space)
        touched_ids = [str(t["to_id"]) for t in touched]
        counts = await self._refresh_dormancy(touched_ids, space=target_space)
        try:
            await self.mark_concepts_dirty_for_items(
                entity_ids=touched_ids,
                space=target_space,
                refresh_dormancy=True,
            )
        except Exception as e:
            logger.debug("Concept dirty refresh after document tombstone skipped: %s", e)

        return {
            "chunks": len(chunk_ids),
            "mentions": len(touched_ids),
            "dormant": counts["entities_dormant"],
            "relations_withdrawn": withdrawn,
            "relations_orphaned": counts["relations_orphaned"],
        }

    async def get_entity_source_doc_keys(
        self,
        entity_ids: Sequence[str],
        *,
        space: Optional[str] = None,
    ) -> Dict[str, List[str]]:
        """Batch-resolve sorted distinct non-tombstoned ``doc_key`` values per entity ID."""
        clean_ids: List[int] = []
        for eid in entity_ids:
            try:
                clean_ids.append(int(eid))
            except (TypeError, ValueError):
                continue
        if not clean_ids:
            return {}

        target_space = space if space is not None else self.space
        mentions_ref = self.client._get_table_ref("doc_mentions", self.realm)
        docs_ref = self.client._get_table_ref("documents", self.realm)

        args: List[Any] = [self.realm, list(dict.fromkeys(clean_ids))]
        space_clause = ""
        if target_space and target_space != RESERVED_SPACE_ALL:
            args.append(target_space)
            space_clause = f" AND d.space = ${len(args)}"

        rows = await self.client._fetch(
            f"SELECT m.to_id AS entity_id, d.payload->>'doc_key' AS doc_key "
            f"FROM {mentions_ref} m "
            f"JOIN {docs_ref} d ON d.realm = m.realm AND d.id = m.from_id "
            f"WHERE m.realm = $1 AND m.to_id = ANY($2::bigint[]){space_clause} "
            f"  AND (d.payload->>'tombstoned_at') IS NULL "
            f"  AND COALESCE((d.payload->>'tombstoned')::boolean, false) = false "
            f"  AND d.payload->>'doc_key' IS NOT NULL",
            *args,
        )
        grouped: Dict[str, set[str]] = {}
        for r in rows:
            dk = r["doc_key"]
            if dk:
                grouped.setdefault(str(r["entity_id"]), set()).add(str(dk))
        return {eid: sorted(keys) for eid, keys in grouped.items()}

    async def get_relation_source_doc_keys(
        self,
        edge_ids: Sequence[str],
        *,
        space: Optional[str] = None,
    ) -> Dict[str, List[str]]:
        """Batch-resolve sorted distinct non-tombstoned ``doc_key`` values per relation ID."""
        clean_ids: List[int] = []
        for eid in edge_ids:
            try:
                clean_ids.append(int(eid))
            except (TypeError, ValueError):
                continue
        if not clean_ids:
            return {}

        target_space = space if space is not None else self.space
        rels_ref = self.client._get_table_ref("relations", self.realm)
        docs_ref = self.client._get_table_ref("documents", self.realm)

        args: List[Any] = [self.realm, list(dict.fromkeys(clean_ids))]
        space_clause = ""
        if target_space and target_space != RESERVED_SPACE_ALL:
            args.append(target_space)
            space_clause = f" AND d.space = ${len(args)}"

        rows = await self.client._fetch(
            f"SELECT r.id AS edge_id, d.payload->>'doc_key' AS doc_key "
            f"FROM {rels_ref} r "
            f"JOIN LATERAL jsonb_array_elements_text(COALESCE(r.payload->'sources', '[]'::jsonb)) AS s(val) ON true "
            f"JOIN {docs_ref} d ON d.realm = r.realm AND d.id::text = s.val "
            f"WHERE r.realm = $1 AND r.id = ANY($2::bigint[]){space_clause} "
            f"  AND (d.payload->>'tombstoned_at') IS NULL "
            f"  AND COALESCE((d.payload->>'tombstoned')::boolean, false) = false "
            f"  AND d.payload->>'doc_key' IS NOT NULL",
            *args,
        )
        grouped: Dict[str, set[str]] = {}
        for r in rows:
            dk = r["doc_key"]
            if dk:
                grouped.setdefault(str(r["edge_id"]), set()).add(str(dk))
        return {eid: sorted(keys) for eid, keys in grouped.items()}

    async def _withdraw_relation_sources(self, chunk_ids: List[int], space: Optional[str] = None) -> int:
        """Remove deleted chunks from relation provenance and recompute weight.

        A relation left with no contributing chunk is marked dormant rather than
        deleted, matching how orphaned entities are handled: the assertion was
        genuinely made once, and the audit trail is meant to keep it.

        Set-based on purpose. This previously loaded every relation in the space
        and filtered in Python, so the cost of deleting one document grew with
        the size of the whole graph. The ``?|`` test touches only rows whose
        provenance actually names a deleted chunk.

        Source entries are compared as text on both sides. They are written from
        ``Vertex.id``, which is a string today; coercing explicitly means a
        future numeric identifier cannot silently stop matching and strand
        provenance the way the pre-provenance rows were stranded.
        """
        if not chunk_ids:
            return 0
        target_space = space or self.space
        rels_ref = self.client._get_table_ref("relations", self.realm)
        wanted = [str(c) for c in chunk_ids]
        now = _utc_now()

        rows = await self.client._fetch(
            f"WITH kept AS ( "
            f"  SELECT r.id, "
            f"         COALESCE(jsonb_agg(s.val) FILTER (WHERE s.val IS NOT NULL), '[]'::jsonb) AS remaining "
            f"  FROM {rels_ref} r "
            f"  LEFT JOIN LATERAL jsonb_array_elements_text(r.payload->'sources') AS s(val) "
            f"    ON s.val <> ALL($3::text[]) "
            f"  WHERE r.realm = $1 AND r.space = $2 AND r.payload->'sources' ?| $3::text[] "
            f"  GROUP BY r.id "
            f") "
            f"UPDATE {rels_ref} r SET payload = CASE "
            f"  WHEN jsonb_array_length(k.remaining) > 0 THEN "
            f"    (r.payload - 'dormant_since' - 'dormant_reason') "
            f"      || jsonb_build_object('sources', k.remaining, "
            f"                            'weight', jsonb_array_length(k.remaining)) "
            f"      || CASE WHEN r.payload ? 'dormant_since' "
            f"              THEN jsonb_build_object('revived_at', $4::text) "
            f"              ELSE '{{}}'::jsonb END "
            f"  ELSE "
            f"    r.payload || jsonb_build_object('sources', k.remaining, 'weight', 1, "
            f"                                   'dormant_since', $4::text, "
            f"                                   'dormant_reason', $5::text) "
            f"END "
            f"FROM kept k WHERE r.id = k.id AND r.realm = $1 "
            f"RETURNING r.id",
            self.realm, target_space, wanted, now, DORMANT_SOURCES_WITHDRAWN,
        )
        return len(rows)

    async def _mark_orphaned_relations(self, space: Optional[str] = None,
                                       entity_ids: Optional[List[str]] = None) -> int:
        """Mark dormant any relation whose endpoints have both gone dormant.

        This is how relations written before provenance existed become
        reachable. Their ``sources`` is null, so withdrawal can never match
        them and no document deletion could ever retire them --- they simply
        outlived every document that asserted them, invisibly. Provenance
        cannot be reconstructed after the fact, but the graph carries the
        evidence anyway: if neither endpoint is mentioned by any surviving
        document, nothing in the corpus still asserts the relation.

        Both endpoints, not either. A relation from a dormant entity to a live
        one is still evidence about the live one, and retiring it would delete
        knowledge the corpus still supports.

        ``entity_ids`` narrows the scan to relations touching entities whose
        dormancy just changed, which is what document deletion wants. Without
        it the rule is applied across the space, which is what the sweep wants.
        """
        target_space = space or self.space
        rels_ref = self.client._get_table_ref("relations", self.realm)
        ents_ref = self.client._get_table_ref("entities", self.realm)
        now = _utc_now()

        args: List[Any] = [self.realm, target_space, now, DORMANT_ORPHANED_ENDPOINTS]
        scope = ""
        if entity_ids is not None:
            if not entity_ids:
                return 0
            args.append([int(e) for e in entity_ids])
            scope = " AND (r.from_id = ANY($5::bigint[]) OR r.to_id = ANY($5::bigint[]))"

        rows = await self.client._fetch(
            f"UPDATE {rels_ref} r "
            f"SET payload = r.payload || jsonb_build_object('dormant_since', $3::text, "
            f"                                              'dormant_reason', $4::text) "
            f"FROM {ents_ref} a, {ents_ref} b "
            f"WHERE r.realm = $1 AND r.space = $2 "
            f"  AND a.realm = $1 AND a.id = r.from_id "
            f"  AND b.realm = $1 AND b.id = r.to_id "
            f"  AND (r.payload->>'dormant_since') IS NULL "
            f"  AND (a.payload->>'dormant_since') IS NOT NULL "
            f"  AND (b.payload->>'dormant_since') IS NOT NULL"
            f"{scope} "
            f"RETURNING r.id",
            *args,
        )
        return len(rows)

    async def _revive_orphaned_relations(self, space: Optional[str] = None,
                                         entity_ids: Optional[List[str]] = None) -> int:
        """Revive relations that went dormant only because their endpoints had.

        The symmetric half of :meth:`_mark_orphaned_relations`. An entity that is
        mentioned again revives, and a relation retired purely because both its
        endpoints were unmentioned has lost its reason to be dormant.

        Restricted to ``orphaned_endpoints``. A relation whose sources were
        withdrawn is dormant for a stronger reason --- the documents that
        asserted it are gone --- and a neighbouring entity reappearing does not
        re-assert it.
        """
        target_space = space or self.space
        rels_ref = self.client._get_table_ref("relations", self.realm)
        ents_ref = self.client._get_table_ref("entities", self.realm)
        now = _utc_now()

        args: List[Any] = [self.realm, target_space, DORMANT_ORPHANED_ENDPOINTS, now]
        scope = ""
        if entity_ids is not None:
            if not entity_ids:
                return 0
            args.append([int(e) for e in entity_ids])
            scope = " AND (r.from_id = ANY($5::bigint[]) OR r.to_id = ANY($5::bigint[]))"

        rows = await self.client._fetch(
            f"UPDATE {rels_ref} r "
            f"SET payload = (r.payload - 'dormant_since' - 'dormant_reason') "
            f"              || jsonb_build_object('revived_at', $4::text) "
            f"FROM {ents_ref} a, {ents_ref} b "
            f"WHERE r.realm = $1 AND r.space = $2 "
            f"  AND a.realm = $1 AND a.id = r.from_id "
            f"  AND b.realm = $1 AND b.id = r.to_id "
            f"  AND (r.payload->>'dormant_reason') = $3 "
            f"  AND ((a.payload->>'dormant_since') IS NULL "
            f"       OR (b.payload->>'dormant_since') IS NULL)"
            f"{scope} "
            f"RETURNING r.id",
            *args,
        )
        return len(rows)

    async def sweep_orphaned_relations(self, space: Optional[str] = None) -> int:
        """Apply the orphaned-endpoint rule across a space; returns rows marked.

        One-shot repair for deployments carrying relations written before
        provenance existed. Those rows cannot be retired by document deletion
        however many documents are removed, because there is nothing recorded
        to withdraw. Running this once retires the ones the corpus no longer
        supports, without re-indexing and without deleting anything.

        Safe to run repeatedly: it only ever touches relations that are
        currently live and whose endpoints are both dormant.
        """
        return await self._mark_orphaned_relations(space=space)

    async def refresh_dormancy(self, entity_ids: List[str], space: Optional[str] = None) -> int:
        """Mark entities with no remaining mentions dormant, and revive the rest.

        Returns the number of entities newly marked dormant. See
        :meth:`_refresh_dormancy` for the relation bookkeeping this also drives.
        """
        counts = await self._refresh_dormancy(entity_ids, space=space)
        return counts["entities_dormant"]

    async def _refresh_dormancy(self, entity_ids: List[str],
                                space: Optional[str] = None) -> Dict[str, int]:
        """Entity dormancy, plus the relation dormancy that follows from it.

        Dormancy tracks *document mentions* only. It is deliberately independent
        of relation supersession: a superseded relation still evidences that its
        entities exist, so it must never push an entity dormant.

        Relations are synchronised here because this is the only place entity
        dormancy changes, and doing it anywhere else would let the two drift.
        Both directions run: indexing calls this with newly mentioned entities,
        so a relation stranded by an earlier deletion revives with the entity
        that came back.
        """
        if not entity_ids:
            return {"entities_dormant": 0, "relations_orphaned": 0, "relations_revived": 0}
        target_space = space or self.space
        ents_ref = self.client._get_table_ref("entities", self.realm)
        mentions_ref = self.client._get_table_ref("doc_mentions", self.realm)
        docs_ref = self.client._get_table_ref("documents", self.realm)

        rows = await self.client._fetch(
            f"SELECT e.id, e.payload, "
            f"       (SELECT count(*) FROM {mentions_ref} m "
            f"        JOIN {docs_ref} d ON d.realm = m.realm AND d.id = m.from_id "
            f"        WHERE m.realm = e.realm AND m.to_id = e.id "
            f"          AND (d.payload->>'tombstoned_at') IS NULL "
            f"          AND COALESCE((d.payload->>'tombstoned')::boolean, false) = false) AS mentions "
            f"FROM {ents_ref} e WHERE e.realm = $1 AND e.space = $2 AND e.id = ANY($3::bigint[])",
            self.realm, target_space, [int(e) for e in entity_ids],
        )

        marked = 0
        for row in rows:
            payload = row["payload"] if isinstance(row["payload"], dict) else json.loads(row["payload"])
            has_mentions = int(row["mentions"]) > 0
            was_dormant = payload.get("dormant_since") is not None

            if has_mentions and was_dormant:
                payload.pop("dormant_since", None)          # revived by a new mention
                payload["revived_at"] = datetime.now(timezone.utc).isoformat()
            elif not has_mentions and not was_dormant:
                payload["dormant_since"] = datetime.now(timezone.utc).isoformat()
                marked += 1
            else:
                continue

            await self.client._execute(
                f"UPDATE {ents_ref} SET payload = $1::jsonb WHERE realm = $2 AND id = $3",
                json.dumps(payload), self.realm, int(row["id"]),
            )

        ids = [str(r["id"]) for r in rows]
        return {
            "entities_dormant": marked,
            "relations_orphaned": await self._mark_orphaned_relations(
                space=target_space, entity_ids=ids),
            "relations_revived": await self._revive_orphaned_relations(
                space=target_space, entity_ids=ids),
        }

    # ---------------------------------------------------------------- entities

    async def find_entity_by_name(self, name: str, space: Optional[str] = None) -> Optional[Vertex]:
        """Look up an entity by canonical name, then by recorded alias.

        Alias lookup is what merges 'Babbage' into 'Charles Babbage'. Without it
        the same real-world entity fragments across vertices, and a traversal
        starting at one form cannot reach facts attached to the other.
        """
        target_space = space or self.space
        table_ref = self.client._get_table_ref("entities", self.realm)

        rows = await self.client._fetch(
            f"SELECT id FROM {table_ref} "
            f"WHERE realm = $1 AND space = $2 AND lower(payload->>'name') = lower($3) LIMIT 1",
            self.realm, target_space, name
        )
        if not rows:
            rows = await self.client._fetch(
                f"SELECT id FROM {table_ref} "
                f"WHERE realm = $1 AND space = $2 "
                f"AND EXISTS (SELECT 1 FROM jsonb_array_elements_text("
                f"  COALESCE(payload->'aliases', '[]'::jsonb)) a WHERE lower(a) = lower($3)) "
                f"LIMIT 1",
                self.realm, target_space, name
            )
        if not rows:
            return None
        return await self.client.get_vertex(
            "entities",
            realm=self.realm,
            vertex_id=str(rows[0]["id"]),
            include_embedding=False,
        )

    async def find_entity(self, name: str, space: Optional[str] = None) -> Optional[Vertex]:
        """Alias for :meth:`find_entity_by_name`."""
        return await self.find_entity_by_name(name, space=space)

    async def _record_entity_snapshot(
        self,
        entity_id: str,
        snapshot: Dict[str, Any],
        *,
        timestamp: Optional[Union[str, datetime]] = None,
    ) -> None:
        """Append an entity state snapshot to ``entities_data`` via post-graph.

        Degrades cleanly to a no-op if the realm's ``entities`` table was
        provisioned with ``history=False``.
        """
        ts = _parse_utc_datetime(timestamp) if timestamp is not None else None
        try:
            await self.client.add_vertex_data(
                "entities",
                realm=self.realm,
                vertex_id=str(entity_id),
                payload=snapshot,
                timestamp=ts,
                embedding=None,
            )
        except TableNotFoundError:
            logger.debug(
                "entities_data table not present in realm %r; skipping entity snapshot.",
                self.realm,
            )

    async def get_entity_history(
        self,
        entity_id: str,
        *,
        limit: Optional[int] = None,
    ) -> List[Any]:
        """Return append-only entity snapshots (newest first) via post-graph.

        Returns an empty list when the table has no history shadow table or no
        recorded snapshots (for example, pre-existing graphs indexed before
        entity history snapshotting was enabled).
        """
        try:
            return await self.client.get_vertex_data(
                "entities",
                realm=self.realm,
                vertex_id=str(entity_id),
                limit=limit,
                include_embedding=False,
            )
        except TableNotFoundError:
            return []

    async def get_entity_mentioning_documents(
        self,
        entity_id: str,
        *,
        space: Optional[str] = None,
    ) -> List[Vertex]:
        """Return live non-tombstoned document chunks mentioning *entity_id*.

        Uses post-graph's ``get_neighbors`` abstraction over ``doc_mentions``
        with zero raw SQL.
        """
        target_space = space or self.space
        try:
            neighbors = await self.client.get_neighbors(
                realm=self.realm,
                vertex_table="entities",
                vertex_id=str(entity_id),
                edge_tables=["doc_mentions"],
                direction="in",
            )
        except TableNotFoundError:
            return []

        docs: List[Vertex] = []
        seen: Set[str] = set()
        for doc_v, _edge in neighbors:
            did = str(doc_v.id)
            if did in seen:
                continue
            if target_space and target_space != RESERVED_SPACE_ALL:
                if (doc_v.space or "default") != target_space:
                    continue
            doc_payload = doc_v.payload if isinstance(doc_v.payload, dict) else {}
            if doc_payload.get("tombstoned_at") or doc_payload.get("tombstoned"):
                continue
            seen.add(did)
            docs.append(doc_v)
        return docs

    async def upsert_entity(
        self,
        name: str,
        entity_type: str,
        description: str,
        embedding: List[float],
        space: Optional[str] = None,
        aliases: Optional[List[str]] = None,
        *,
        believed_at: Optional[Union[str, datetime]] = None,
    ) -> Vertex:
        """Upsert an entity vertex, resolving by canonical name or alias.

        Without this, every mention of an entity creates a fresh vertex, so the same
        real-world entity appearing in two documents ends up as two disconnected
        nodes, which defeats cross-document graph traversal.

        Merge policy: a more specific value never loses to a placeholder. The
        engine creates bare ``Concept`` stubs for triple endpoints that were not
        returned as full entities, and those must not overwrite a real type or
        description recorded earlier. The longer of two competing canonical names
        wins, so 'Babbage' upgrades to 'Charles Babbage' rather than the reverse.

        Append-only state snapshots are recorded in ``entities_data`` via
        post-graph's ``add_vertex_data`` API on initial creation and whenever
        canonical name, type, description, or aliases change, enabling exact
        point-in-time historical description reconstruction under
        ``as_believed_at``.
        """
        target_space = space or self.space
        if target_space == RESERVED_SPACE_ALL:
            raise ValueError(
                f"'{RESERVED_SPACE_ALL}' is a query-time filter only and cannot be written to."
            )
        incoming_aliases = [a for a in (aliases or []) if a and a.strip()]
        believed_dt = _parse_utc_datetime(believed_at) if believed_at is not None else None

        existing = await self.find_entity_by_name(name, space=target_space)
        if existing is None:
            for alias in incoming_aliases:
                existing = await self.find_entity_by_name(alias, space=target_space)
                if existing is not None:
                    break

        created: Optional[Vertex] = None
        if existing is None:
            payload: Dict[str, Any] = {
                "name": name,
                "type": entity_type,
                "description": description,
                "aliases": sorted({a for a in incoming_aliases if a.lower() != name.lower()}),
            }
            if believed_dt is not None:
                payload["first_seen_at"] = believed_dt.isoformat()
                payload["last_believed_at"] = believed_dt.isoformat()
            try:
                created = await self.client.upsert_vertex(
                    "entities",
                    realm=self.realm,
                    space=target_space,
                    payload=payload,
                    embedding=embedding,
                )
            except Exception:
                # Lost a race against a concurrent writer inserting the same name.
                existing = await self.find_entity_by_name(name, space=target_space)
                if existing is None:
                    raise

        if created is not None:
            await self._record_entity_snapshot(
                created.id,
                _entity_snapshot_payload(payload),
                timestamp=believed_dt or created.created_at,
            )
            return created

        prev = existing.payload or {}
        prev_name = prev.get("name") or name
        # Prefer the fuller surface form as canonical; demote the other to alias.
        canonical = name if len(name) > len(prev_name) else prev_name
        superseded = prev_name if canonical != prev_name else name

        merged_aliases = {a for a in prev.get("aliases") or [] if a}
        merged_aliases.update(incoming_aliases)
        if superseded and superseded.lower() != canonical.lower():
            merged_aliases.add(superseded)
        merged_aliases = sorted({a for a in merged_aliases if a.lower() != canonical.lower()})

        merged_type = entity_type if entity_type and entity_type != "Concept" else prev.get("type") or entity_type
        merged_desc = prev.get("description") or description or ""
        if description and len(description) > len(merged_desc):
            merged_desc = description

        prev_snap = _entity_snapshot_payload(prev)
        payload = {
            "name": canonical,
            "type": merged_type,
            "description": merged_desc,
            "aliases": merged_aliases,
        }
        new_snap = _entity_snapshot_payload(payload)
        changed = new_snap != prev_snap

        backfilled_earlier = False
        if believed_dt is not None:
            prev_first = _parse_utc_datetime(prev.get("first_seen_at") or prev.get("t_created"))
            if prev_first is None and existing.created_at is not None:
                prev_first = _parse_utc_datetime(existing.created_at)
            if prev_first is None or believed_dt < prev_first:
                payload["first_seen_at"] = believed_dt.isoformat()
                backfilled_earlier = prev_first is not None and believed_dt < prev_first
            prev_last = _parse_utc_datetime(prev.get("last_believed_at"))
            if prev_last is None or believed_dt > prev_last:
                payload["last_believed_at"] = believed_dt.isoformat()

        if changed:
            # Backfill a baseline snapshot for pre-existing entities created
            # before entity history snapshotting was enabled so post-cutoff
            # mutations preserve their pre-cutoff description.
            prior_history = await self.get_entity_history(existing.id, limit=1)
            if not prior_history:
                baseline_ts = (
                    _parse_utc_datetime(prev.get("first_seen_at") or prev.get("t_created"))
                    or _parse_utc_datetime(existing.created_at)
                    or _parse_utc_datetime(existing.updated_at)
                )
                await self._record_entity_snapshot(
                    existing.id,
                    prev_snap,
                    timestamp=baseline_ts,
                )

        updated = await self.client.upsert_vertex(
            "entities",
            realm=self.realm,
            vertex_id=existing.id,
            space=target_space,
            payload=payload,
            embedding=embedding,
        )

        if backfilled_earlier:
            earlier_snap = _entity_snapshot_payload({
                "name": name,
                "type": entity_type,
                "description": description,
                "aliases": sorted({a for a in incoming_aliases if a.lower() != name.lower()}),
            })
            await self._record_entity_snapshot(
                updated.id,
                earlier_snap,
                timestamp=believed_dt,
            )
        elif changed:
            await self._record_entity_snapshot(
                updated.id,
                new_snap,
                timestamp=believed_dt or updated.updated_at,
            )

        return updated

    # ------------------------------------------------------------------- edges

    async def find_relation(self, from_id: str, relation_type: str, to_id: str, space: Optional[str] = None) -> Optional[Edge]:
        """Locate an existing edge for a (subject, predicate, object) triple.

        When multiple belief epochs exist for the triple, prefers an active
        (`superseded_by` absent) edge over a retracted historical one, newest
        first within each group.
        """
        target_space = space or self.space
        neighbors = await self.client.get_neighbors(
            realm=self.realm,
            vertex_table="entities",
            vertex_id=str(from_id),
            edge_tables=["relations"],
            direction="out",
        )
        matches = [
            edge
            for _v, edge in neighbors
            if (target_space == RESERVED_SPACE_ALL or (edge.space or "default") == target_space)
            and str(edge.to_id) == str(to_id)
            and edge.relation_type == relation_type
        ]
        if not matches:
            return None
        matches.sort(
            key=lambda e: (
                0 if (e.payload or {}).get("superseded_by") is None else 1,
                -int(e.id),
            )
        )
        return matches[0]

    async def add_relation(
        self,
        from_entity: Vertex,
        to_entity: Vertex,
        relation_type: str,
        description: Optional[str] = None,
        space: Optional[str] = None,
        embedding: Optional[List[float]] = None,
        negated: bool = False,
        confidence: float = 1.0,
        valid_from: Optional[str] = None,
        valid_to: Optional[str] = None,
        source_chunk: Optional[str] = None,
        *,
        t_created: Optional[Union[str, datetime]] = None,
    ) -> Edge:
        """Upsert an active same-polarity relation, or open a new belief epoch.

        The same active triple extracted from two chunks must not become two
        edges: re-observing it corroborates ``weight`` and ``sources`` while
        preserving ``t_created``. Conversely, if every earlier row for the
        triple was already superseded (an ``A -> B -> A`` revert) or carried the
        opposite ``negated`` polarity, reusing that row would either keep the
        reverted assertion retracted or silently erase negation. Those cases
        open a fresh edge row so each belief epoch keeps its own transaction
        interval.
        """
        target_space = space or self.space
        neighbors = await self.client.get_neighbors(
            realm=self.realm,
            vertex_table="entities",
            vertex_id=str(from_entity.id),
            edge_tables=["relations"],
            direction="out",
        )
        active_matches = [
            edge
            for _v, edge in neighbors
            if (target_space == RESERVED_SPACE_ALL or (edge.space or "default") == target_space)
            and str(edge.to_id) == str(to_entity.id)
            and edge.relation_type == relation_type
            and (edge.payload or {}).get("superseded_by") is None
            and bool((edge.payload or {}).get("negated", False)) == bool(negated)
        ]
        active_matches.sort(key=lambda e: int(e.id), reverse=True)
        existing = active_matches[0] if active_matches else None

        created_dt = _parse_utc_datetime(t_created) if t_created is not None else None
        created_stamp = created_dt.isoformat() if created_dt is not None else _utc_now()

        if existing is not None:
            prev = existing.payload or {}
            # Weight counts the DISTINCT chunks that asserted this relation, not
            # the number of times it was written. Incrementing blindly meant
            # re-indexing a document made its claims look independently
            # corroborated.
            prior_sources = set(prev.get("sources") or [])
            if source_chunk:
                sources = sorted(prior_sources | {source_chunk})
                weight = max(1, len(sources))
            else:
                # No provenance supplied (direct store use): fall back to counting
                # observations, which is the only signal available.
                sources = sorted(prior_sources)
                weight = int(prev.get("weight", 1)) + 1
            # Start from what is stored so nothing written by another path --
            # audit stamps, metadata -- is lost, then overwrite only the fields
            # this assertion actually determines.
            payload = dict(prev)
            payload.update({
                "description": description or prev.get("description", ""),
                "sources": sources,
                "weight": weight,
                "negated": bool(negated),
                "confidence": max(float(prev.get("confidence", 0.0)), float(confidence)),
                # A stated period, once known, is kept; re-observing the relation
                # without a period must not erase it.
                "valid_from": valid_from or prev.get("valid_from"),
                "valid_to": valid_to or prev.get("valid_to"),
                # Re-observing a relation does not restart its transaction time:
                # the system has believed it since the first observation, and
                # resetting this would erase that from the record.
                "t_created": prev.get("t_created") or created_stamp,
                "t_expired": prev.get("t_expired"),
            })

            # A document asserting this relation again revives it. Without this
            # a relation retired when its last source was deleted stayed
            # invisible for ever: the new chunk joined `sources`, the weight
            # went back up, and the relation still answered nothing, because
            # dormancy was never cleared. Both dormancy reasons revive here --
            # a document asserting the relation outright is stronger evidence
            # than the orphaned-endpoint rule that may have retired it.
            #
            # Only on a documented assertion. A direct store write with no
            # provenance is not a corpus saying the relation holds again, so it
            # must not resurrect what a deletion retired.
            if source_chunk and prev.get("dormant_since") is not None:
                payload.pop("dormant_since", None)
                payload.pop("dormant_reason", None)
                payload["revived_at"] = _utc_now()

            return await self.client.upsert_edge(
                "relations",
                realm=self.realm,
                edge_id=existing.id,
                space=target_space,
                from_id=from_entity.id,
                to_id=to_entity.id,
                relation_type=relation_type,
                payload=payload,
                check_cycle=False,
                embedding=embedding if self.config.embed_relations else None,
                # Requires post-graph >= 1.6.0. Merging cannot remove a key, so
                # under a merge the dormancy popped above would survive in the
                # row and the relation would stay retired.
                replace=True,
            )

        payload = {
            "description": description or "",
            "sources": [source_chunk] if source_chunk else [],
            "weight": 1,
            "negated": bool(negated),
            "confidence": float(confidence),
            # Validity: when the fact was true in the world, as the text states.
            "valid_from": valid_from,
            "valid_to": valid_to,
            # Transaction time: when this system came to believe it. The two are
            # independent (a filing published in 2024 can assert something true
            # in 2019), and collapsing them makes "what did we believe last
            # March" unanswerable, which is the question an audit asks.
            "t_created": created_stamp,
            "t_expired": None,
        }
        return await self.client.add_edge(
            "relations",
            realm=self.realm,
            space=target_space,
            from_id=from_entity.id,
            to_id=to_entity.id,
            relation_type=relation_type,
            payload=payload,
            check_cycle=False,
            embedding=embedding if self.config.embed_relations else None
        )

    async def _ensure_relation_fts_index(self):
        """GIN index over the relation text, for the lexical channel.

        Created by ``initialize_schema`` when ``lexical_search`` is on, and
        also reachable from the first lexical query, which is how a realm
        initialised before this index existed gains it without a migration and
        how a deployment that never calls the lexical channel never pays for
        it.

        The query-path call creates nothing when the index is already there: it
        asks the catalogue first. That is what lets a deployment provision its
        realm as an owning role and query it as a restricted one -- the shape
        row-level security requires, since an owner may turn RLS off -- because
        CREATE INDEX demands ownership of the table and PostgreSQL checks for
        it before evaluating IF NOT EXISTS, so the statement is refused to a
        non-owner even when it would have done nothing.

        `IF NOT EXISTS` is not atomic. Two sessions can both find the index
        absent and then race to insert into pg_class, and the loser gets a
        unique violation on pg_class_relname_nsp_index rather than the silent
        no-op the clause implies. Concurrent first queries hit this reliably —
        six parallel questions against a fresh realm failed here, and the
        failure surfaced as a lost query rather than as anything about indexes.

        Two guards, because they cover different races. The lock serialises
        callers inside this process; catching the violation covers separate
        processes and connections, which no in-process lock can reach. Either
        way the index exists afterwards, which is all the caller needs.
        """
        if self._fts_index_ready:
            return
        async with self._fts_index_lock:
            if self._fts_index_ready:
                return
            table_ref = self.client._get_table_ref("relations", self.realm)
            index_name = f"{self.realm}_relations_fts"

            # Look before creating. Not an optimisation: CREATE INDEX requires
            # ownership of the table, and PostgreSQL checks that *before* it
            # evaluates IF NOT EXISTS — so for a role that does not own the
            # table the statement is refused whether or not the index is
            # already there, and nothing a deployer does in advance can make a
            # lazy CREATE safe. The catalogue read below needs only USAGE on
            # the schema, so a realm initialised by its owner stays queryable
            # by a restricted role, which is the point of initialising as one
            # role and querying as another.
            if await self._relation_exists(index_name):
                self._fts_index_ready = True
                return

            try:
                await self.client._execute(
                    f'CREATE INDEX IF NOT EXISTS "{index_name}" ON {table_ref} USING gin ('
                    f"to_tsvector('english', coalesce(relation_type, '') || ' ' || "
                    f"coalesce(payload->>'description', '')))"
                )
            except Exception as e:
                # 23505 is unique_violation; the message check covers drivers
                # that do not expose sqlstate. Anything else is a real failure
                # and must not be swallowed — a missing index would otherwise
                # turn into an empty lexical channel that looks disabled.
                text = f"{getattr(e, 'sqlstate', '')} {e}".lower()
                if "23505" in text or "duplicate key" in text:
                    logger.debug("Relation FTS index %r created concurrently.",
                                 index_name)
                elif "42501" in text or "must be owner" in text:
                    # The check above found no index, so this is a non-owner
                    # against a realm that genuinely lacks one. The driver's
                    # message names a table the caller never asked to alter, so
                    # say what to do about it instead.
                    if await self._relation_exists(index_name):
                        logger.debug("Relation FTS index %r appeared concurrently.",
                                     index_name)
                    else:
                        raise SchemaError(
                            f"The lexical retrieval channel needs the index "
                            f"{index_name!r}, and this role may not create it: {e}. "
                            f"CREATE INDEX requires ownership of the table, so a "
                            f"role holding only SELECT/INSERT/UPDATE cannot build "
                            f"it on demand. Run initialize_schema() against this "
                            f"realm as the role that owns its tables — it is "
                            f"idempotent and creates this index when lexical_search "
                            f"is on — or set lexical_search=False to retrieve "
                            f"without this channel."
                        ) from e
                else:
                    raise
            self._fts_index_ready = True

    async def _relation_exists(self, name: str) -> bool:
        """Whether a relation of this name exists in the realm's schema.

        A catalogue read, which any role holding USAGE on the schema may make:
        no DDL and no ownership. ``to_regclass`` answers NULL rather than
        raising when the name does not resolve, including when the schema
        itself does not exist.
        """
        qualified = (f'"{self.realm}"."{name}"' if self.client.schema_per_realm
                     else f'"{name}"')
        rows = await self.client._fetch(
            "SELECT to_regclass($1) IS NOT NULL AS present", qualified)
        return bool(rows and rows[0]["present"])

    async def search_relations_text(self, query: str, top_k: int = 20,
                                    space: Optional[str] = None,
                                    include_dormant: bool = False) -> List[Tuple[Edge, float]]:
        """Lexical search over relations, ranked by ts_rank.

        The third candidate generator, alongside entity traversal and relation
        embeddings. It exists because embeddings are weakest exactly where
        lexical matching is strongest: rare identifiers that carry the meaning
        but sit nowhere useful in vector space — a part number, a statute, a
        model designation like ``737-9``. Those are frequently the terms a
        question turns on, and a nearest-neighbour search will happily return
        semantically adjacent relations that mention none of them.

        Uses PostgreSQL's own full-text search, so this adds a GIN index and no
        new infrastructure.
        """
        if not (query or "").strip():
            return []
        await self._ensure_relation_fts_index()
        # OR the terms, do not AND them. websearch_to_tsquery and
        # plainto_tsquery both require every term to appear in the same row, so
        # a natural-language question demands that one relation contain all of
        # "role", "faa", "play", "across" and "filings" — which nothing does.
        # The channel then returns nothing and looks disabled rather than
        # wrong. Retrieval wants any-term matching, ranked; ts_rank already
        # rewards rows matching more of them.
        terms = [w for w in re.findall(r"[\w-]+", query.lower()) if len(w) > 2]
        if not terms:
            return []
        tsquery = " | ".join(terms)
        target_space = space or self.space
        table_ref = self.client._get_table_ref("relations", self.realm)
        dormant_sql = "" if include_dormant else "  AND " + _not_dormant("r") + " "
        rows = await self.client._fetch(
            f"SELECT r.id, r.realm, r.space, r.from_id, r.to_id, r.relation_type, r.payload, "
            f"       r.created_at, r.updated_at, "
            f"       ts_rank(to_tsvector('english', coalesce(r.relation_type, '') || ' ' || "
            f"               coalesce(r.payload->>'description', '')), "
            f"               to_tsquery('english', $3)) AS rank "
            f"FROM {table_ref} r "
            f"WHERE r.realm = $1 AND r.space = $2 "
            f"{dormant_sql}"
            f"  AND to_tsvector('english', coalesce(r.relation_type, '') || ' ' || "
            f"      coalesce(r.payload->>'description', '')) "
            f"      @@ to_tsquery('english', $3) "
            f"ORDER BY rank DESC LIMIT $4",
            self.realm, target_space, tsquery, int(top_k),
        )
        out: List[Tuple[Edge, float]] = []
        for r in rows:
            out.append((self._row_to_edge(r), float(r["rank"])))
        return out

    async def search_similar_relations(self, query_vec: List[float], top_k: int = 5,
                                       space: Optional[str] = None,
                                       include_dormant: bool = False) -> List[Tuple[Edge, float]]:
        """Vector similarity search over relation edges.

        Optional feature: requires ``RAGConfig.embed_relations``. Most retrieval
        reaches relations by traversing from a matched entity instead.
        """
        if not self.config.embed_relations:
            return []
        if include_dormant:
            return await self.client.vector_search_edges(
                "relations",
                realm=self.realm,
                space=space,
                query_vector=query_vec,
                top_k=top_k,
                include_embedding=False,
            )
        # The edge vector search takes no predicate, so over-fetch and drop the
        # retired rows rather than returning them. Widened by a fixed factor so
        # a handful of dormant neighbours cannot starve the channel; a caller
        # asking for k still gets at most k.
        hits = await self.client.vector_search_edges(
            "relations",
            realm=self.realm,
            space=space,
            query_vector=query_vec,
            top_k=max(top_k * 4, top_k + 20),
            include_embedding=False,
        )
        kept = [(e, d) for e, d in hits if not (e.payload or {}).get("dormant_since")]
        return kept[:top_k]

    async def supersede_conflicting(
        self,
        from_id: str,
        to_id: str,
        new_predicate: str,
        new_edge_id: str,
        exclusive_groups: List[Set[str]],
        space: Optional[str] = None,
    ) -> List[str]:
        """Close earlier relations that the new one contradicts.

        Two predicates in the same exclusive group cannot both hold between the
        same pair — "friend_of" and "enemy_of" are not simultaneously true. Left
        alone, both edges reach retrieval as current facts and the answer becomes
        "they are friends and also enemies".

        Resolution is by document order, not by dates: the newer assertion wins.
        That deliberately avoids depending on the model to state a period, which
        it does only when the text happens to say so.

        Superseded edges are marked, never deleted — the history is the point.
        """
        predicate = (new_predicate or "").strip().lower()
        norm_pred = normalise_predicate(predicate)
        conflicts: Set[str] = set()
        for group in exclusive_groups:
            lowered = {g.lower() for g in group if g}
            normed = {normalise_predicate(g) for g in group if g}
            if predicate in lowered or (norm_pred and norm_pred in normed):
                conflicts |= lowered | normed
        conflicts -= {predicate, norm_pred, ""}
        if not conflicts:
            return []

        target_space = space or self.space
        table_ref = self.client._get_table_ref("relations", self.realm)
        rows = await self.client._fetch(
            f"SELECT id, relation_type, payload FROM {table_ref} "
            f"WHERE realm = $1 AND space = $2 AND from_id = $3 AND to_id = $4 "
            f"AND lower(relation_type) = ANY($5::text[]) AND id <> $6 "
            f"AND (payload->>'superseded_by') IS NULL",
            self.realm, target_space, int(from_id), int(to_id),
            sorted(conflicts), int(new_edge_id),
        )

        superseded = []
        for row in rows:
            payload = row["payload"] if isinstance(row["payload"], dict) else json.loads(row["payload"])
            if payload.get("superseded_by"):
                continue
            payload["superseded_by"] = str(new_edge_id)
            # The moment this system stopped believing the fact, as distinct
            # from the moment the fact stopped being true. A row that is
            # superseded is still the correct answer to a question asked about
            # an earlier belief state.
            payload["t_expired"] = _utc_now()
            await self.client._execute(
                f"UPDATE {table_ref} SET payload = $1::jsonb WHERE realm = $2 AND id = $3",
                json.dumps(payload), self.realm, int(row["id"]),
            )
            superseded.append(str(row["id"]))
        if superseded:
            await self._maybe_demote_superseded_relations(superseded)
        return superseded

    async def supersede_opposite_polarity(
        self,
        from_id: str,
        to_id: str,
        predicate: str,
        new_negated: bool,
        new_edge_id: str,
        space: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Close active edges between the same endpoints whose polarity flipped."""
        target_space = space or self.space
        norm_pred = normalise_predicate(predicate)
        neighbors = await self.client.get_neighbors(
            realm=self.realm,
            vertex_table="entities",
            vertex_id=str(from_id),
            edge_tables=["relations"],
            direction="out",
        )
        candidates: List[Tuple[Vertex, Edge]] = []
        for obj_v, edge in neighbors:
            if target_space and target_space != RESERVED_SPACE_ALL:
                if (edge.space or "default") != target_space:
                    continue
            if str(edge.id) == str(new_edge_id) or str(edge.to_id) != str(to_id):
                continue
            if edge.relation_type != predicate and (
                not norm_pred or normalise_predicate(edge.relation_type) != norm_pred
            ):
                continue
            p = edge.payload or {}
            if p.get("superseded_by") or p.get("dormant_since"):
                continue
            if bool(p.get("negated", False)) == bool(new_negated):
                continue
            candidates.append((obj_v, edge))

        if not candidates:
            return []

        subj_v = await self.client.get_vertex(
            "entities",
            realm=self.realm,
            vertex_id=str(from_id),
            payload_fields=["name"],
            include_embedding=False,
        )
        subj_name = (subj_v.payload or {}).get("name", str(from_id)) if subj_v else str(from_id)
        closed = set(
            await self.mark_superseded(
                [str(e.id) for _, e in candidates], str(new_edge_id), space=target_space
            )
        )
        return [
            {
                "id": str(e.id),
                "subject": subj_name,
                "predicate": e.relation_type,
                "old_object": (obj_v.payload or {}).get("name", str(e.to_id)),
                "old_negated": bool((e.payload or {}).get("negated", False)),
                "closed_by_edge_id": str(new_edge_id),
                "reason": "polarity_flip",
            }
            for obj_v, e in candidates
            if str(e.id) in closed
        ]

    async def supersede_functional(
        self,
        from_id: str,
        to_id: str,
        predicate: str,
        new_edge_id: str,
        functional_predicates: Set[str],
        space: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Close active positive edges on the same subject sharing a functional predicate."""
        norm_pred = normalise_predicate(predicate)
        norm_funcs = {normalise_predicate(p) for p in (functional_predicates or set()) if p}
        if not norm_pred or norm_pred not in norm_funcs:
            return []

        target_space = space or self.space
        neighbors = await self.client.get_neighbors(
            realm=self.realm,
            vertex_table="entities",
            vertex_id=str(from_id),
            edge_tables=["relations"],
            direction="out",
        )
        candidates: List[Tuple[Vertex, Edge]] = []
        for old_obj_v, edge in neighbors:
            if target_space and target_space != RESERVED_SPACE_ALL:
                if (edge.space or "default") != target_space:
                    continue
            if str(edge.id) == str(new_edge_id) or str(edge.to_id) == str(to_id):
                continue
            if normalise_predicate(edge.relation_type) != norm_pred:
                continue
            p = edge.payload or {}
            if p.get("superseded_by") or p.get("dormant_since") or p.get("negated", False):
                continue
            candidates.append((old_obj_v, edge))

        if not candidates:
            return []

        subj_v = await self.client.get_vertex(
            "entities",
            realm=self.realm,
            vertex_id=str(from_id),
            payload_fields=["name"],
            include_embedding=False,
        )
        subj_name = (subj_v.payload or {}).get("name", str(from_id)) if subj_v else str(from_id)
        closed = set(
            await self.mark_superseded(
                [str(e.id) for _, e in candidates], str(new_edge_id), space=target_space
            )
        )
        return [
            {
                "id": str(e.id),
                "subject": subj_name,
                "predicate": e.relation_type,
                "old_object": (old_obj_v.payload or {}).get("name", str(e.to_id)),
                "closed_by_edge_id": str(new_edge_id),
                "reason": "functional_predicate",
            }
            for old_obj_v, e in candidates
            if str(e.id) in closed
        ]

    async def get_active_subject_relations(
        self,
        from_id: str,
        space: Optional[str] = None,
        exclude_edge_ids: Optional[Set[str]] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Active non-dormant outgoing relations on a subject, newest first."""
        if limit <= 0:
            return []
        target_space = space or self.space
        subj_v = await self.client.get_vertex(
            "entities",
            realm=self.realm,
            vertex_id=str(from_id),
            payload_fields=["name"],
            include_embedding=False,
        )
        if subj_v is None:
            return []
        subj_name = (subj_v.payload or {}).get("name", str(from_id))
        excluded = {str(eid) for eid in (exclude_edge_ids or set())}

        neighbors = await self.client.get_neighbors(
            realm=self.realm,
            vertex_table="entities",
            vertex_id=str(from_id),
            edge_tables=["relations"],
            direction="out",
        )
        neighbors.sort(key=lambda pair: int(pair[1].id), reverse=True)

        out: List[Dict[str, Any]] = []
        for obj_v, edge in neighbors:
            if target_space and target_space != RESERVED_SPACE_ALL:
                if (edge.space or "default") != target_space:
                    continue
            if str(edge.id) in excluded:
                continue
            p = edge.payload or {}
            if p.get("superseded_by") or p.get("dormant_since"):
                continue
            out.append({
                "id": str(edge.id),
                "subject": subj_name,
                "predicate": edge.relation_type,
                "object": (obj_v.payload or {}).get("name", str(edge.to_id)),
                "negated": bool(p.get("negated", False)),
                "valid_from": p.get("valid_from"),
                "valid_to": p.get("valid_to"),
            })
            if len(out) >= limit:
                break
        return out

    async def find_contradiction_candidates(
        self,
        from_id: str,
        new_edge_id: str,
        limit: int = 8,
        space: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Current relations about the same subject, as candidates to contradict.

        Scoped to the subject rather than the subject-object pair, which is what
        `supersede_conflicting` uses. A contradiction usually changes the object
        — "lives in Paris" then "lives in Berlin" — so a pair-scoped search
        cannot see it by construction. That is precisely the case the
        declarative pass misses.

        Already-superseded relations are excluded: they have been retracted, and
        re-retracting them would rewrite `t_expired` and corrupt the belief
        history that supersession exists to preserve. Newest first, because a
        contradiction is nearly always with a recent assertion.
        """
        target_space = space or self.space
        table_ref = self.client._get_table_ref("relations", self.realm)
        rows = await self.client._fetch(
            f"SELECT id, relation_type, from_id, to_id, payload FROM {table_ref} "
            f"WHERE realm = $1 AND space = $2 AND from_id = $3 AND id <> $4 "
            f"AND (payload->>'superseded_by') IS NULL "
            f"ORDER BY id DESC LIMIT $5",
            self.realm, target_space, int(from_id), int(new_edge_id), int(limit),
        )
        out: List[Dict[str, Any]] = []
        for row in rows:
            payload = row["payload"] if isinstance(row["payload"], dict) else json.loads(row["payload"])
            out.append({
                "id": str(row["id"]),
                "relation_type": row["relation_type"],
                "from_id": str(row["from_id"]),
                "to_id": str(row["to_id"]),
                "description": payload.get("description", ""),
                "valid_from": payload.get("valid_from"),
                "valid_to": payload.get("valid_to"),
            })
        return out

    async def mark_superseded(
        self,
        edge_ids: List[str],
        new_edge_id: str,
        space: Optional[str] = None,
    ) -> List[str]:
        """Retract specific relations in favour of a newer one.

        The write half of `supersede_conflicting`, split out so contradiction
        detection can reuse it and cannot drift from it. Both axes are set the
        same way: `superseded_by` records what replaced the fact, `t_expired`
        when this system stopped believing it.
        """
        if not edge_ids:
            return []
        table_ref = self.client._get_table_ref("relations", self.realm)
        superseded = []
        for edge_id in edge_ids:
            rows = await self.client._fetch(
                f"SELECT id, payload FROM {table_ref} WHERE realm = $1 AND id = $2",
                self.realm, int(edge_id),
            )
            if not rows:
                continue
            payload = rows[0]["payload"] if isinstance(rows[0]["payload"], dict) else json.loads(rows[0]["payload"])
            if payload.get("superseded_by"):
                continue
            payload["superseded_by"] = str(new_edge_id)
            payload["t_expired"] = _utc_now()
            await self.client._execute(
                f"UPDATE {table_ref} SET payload = $1::jsonb WHERE realm = $2 AND id = $3",
                json.dumps(payload), self.realm, int(edge_id),
            )
            superseded.append(str(edge_id))
        if superseded:
            await self._maybe_demote_superseded_relations(superseded)
        return superseded

    async def _maybe_demote_superseded_relations(self, edge_ids: Sequence[str]) -> None:
        """Best-effort negative signal emission on newly superseded relation edges.

        Active only when both ``enable_signals`` and
        ``auto_demote_superseded_signals`` are enabled. Never raises so indexing
        and supersession are never broken by signal errors.
        """
        if not (
            edge_ids
            and self.config.enable_signals
            and self.config.auto_demote_superseded_signals
        ):
            return
        channel = (self.config.auto_demote_superseded_channel or "trust").strip() or "trust"
        delta = float(self.config.auto_demote_superseded_delta)
        if not math.isfinite(delta) or delta == 0.0:
            return
        for eid in edge_ids:
            try:
                await self.emit_relation_signal(
                    str(eid),
                    channel,
                    delta,
                    propagate=False,
                )
            except Exception as e:
                logger.warning(
                    "Auto-demote signal on superseded relation %s failed (non-fatal): %s",
                    eid,
                    e,
                )

    async def add_doc_mention(self, doc_vertex: Vertex, entity_vertex: Vertex, space: Optional[str] = None) -> Optional[Edge]:
        """Link a document chunk to an entity it mentions, at most once.

        Populates the ``doc_mentions`` edge table, which the schema created but
        nothing previously wrote to.
        """
        target_space = space or self.space
        table_ref = self.client._get_table_ref("doc_mentions", self.realm)
        rows = await self.client._fetch(
            f"SELECT 1 FROM {table_ref} WHERE realm = $1 AND space = $2 "
            f"AND from_id = $3 AND to_id = $4 LIMIT 1",
            self.realm, target_space, int(doc_vertex.id), int(entity_vertex.id)
        )
        if rows:
            return None
        return await self.client.add_edge(
            "doc_mentions",
            realm=self.realm,
            space=target_space,
            from_id=doc_vertex.id,
            to_id=entity_vertex.id,
            relation_type="mentions",
            payload={},
            check_cycle=False
        )

    async def find_chunks_mentioning(
        self,
        entity_ids: List[str],
        limit: int = 10,
        space: Optional[str] = None,
        exclude_ids: Optional[List[str]] = None,
    ) -> List[Vertex]:
        """Fetch document chunks that mention any of the given entities.

        This is the payoff of ``doc_mentions``: a question whose wording matches
        an entity but not the passage that explains it still reaches the passage,
        including passages in other documents. Chunks mentioning more of the
        matched entities rank first.
        """
        if not entity_ids:
            return []
        target_space = space or self.space
        docs_ref = self.client._get_table_ref("documents", self.realm)
        mentions_ref = self.client._get_table_ref("doc_mentions", self.realm)

        args: List[Any] = [self.realm, [int(e) for e in entity_ids], limit]
        space_clause = ""
        if target_space and target_space != RESERVED_SPACE_ALL:
            args.append(target_space)
            space_clause = f" AND d.space = ${len(args)}"

        rows = await self.client._fetch(
            f"SELECT d.realm, d.id, d.space, d.fqid, d.payload, d.created_at, d.updated_at, "
            f"       count(*) AS hits "
            f"FROM {mentions_ref} m JOIN {docs_ref} d ON d.realm = m.realm AND d.id = m.from_id "
            f"WHERE m.realm = $1 AND m.to_id = ANY($2::bigint[]){space_clause} "
            f"  AND (d.payload->>'tombstoned_at') IS NULL "
            f"  AND COALESCE((d.payload->>'tombstoned')::boolean, false) = false "
            f"GROUP BY d.realm, d.id, d.space, d.fqid, d.payload, d.created_at, d.updated_at "
            f"ORDER BY hits DESC, d.id ASC LIMIT $3",
            *args
        )

        excluded = {str(x) for x in (exclude_ids or [])}
        out = []
        for r in rows:
            if str(r["id"]) in excluded:
                continue
            out.append(Vertex(
                realm=r["realm"], id=str(r["id"]), space=r.get("space") or "default",
                fqid=r["fqid"],
                payload=r["payload"] if isinstance(r["payload"], dict) else json.loads(r["payload"]),
                created_at=r["created_at"], updated_at=r["updated_at"],
                table_name="documents", _client=self.client,
            ))
        return out

    # ------------------------------------------------------------- communities

    async def graph_snapshot(self, space: Optional[str] = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Fetch the entity graph for clustering.

        Returns (entities, relations) as plain dicts. Negated relations are
        included but flagged, so a detector can weight them and a report can say
        the relation is denied rather than asserted.
        """
        target_space = space or self.space
        ents_ref = self.client._get_table_ref("entities", self.realm)
        rels_ref = self.client._get_table_ref("relations", self.realm)

        args: List[Any] = [self.realm]
        space_clause = ""
        if target_space and target_space != RESERVED_SPACE_ALL:
            args.append(target_space)
            space_clause = " AND space = $2"

        ent_rows = await self.client._fetch(
            f"SELECT id, payload FROM {ents_ref} WHERE realm = $1{space_clause}", *args
        )
        rel_rows = await self.client._fetch(
            f"SELECT id, from_id, to_id, relation_type, payload FROM {rels_ref} "
            f"WHERE realm = $1{space_clause}", *args
        )

        def payload(row):
            return row["payload"] if isinstance(row["payload"], dict) else json.loads(row["payload"])

        entities = []
        for r in ent_rows:
            p = payload(r)
            if self.config.exclude_dormant_entities and p.get("dormant_since"):
                continue
            if p.get("archived_at"):
                continue
            entities.append({
                "id": str(r["id"]), "name": p.get("name"), "type": p.get("type"),
                "description": p.get("description"), "aliases": p.get("aliases") or [],
            })

        relations = []
        for r in rel_rows:
            p = payload(r)
            # Without this a deleted document comes back through the community
            # summaries built over its relations, which is the same leak by a
            # slower route.
            if p.get("dormant_since"):
                continue
            relations.append({
                "id": str(r["id"]), "from_id": str(r["from_id"]), "to_id": str(r["to_id"]),
                "predicate": r["relation_type"], "description": p.get("description", ""),
                "weight": p.get("weight", 1), "negated": bool(p.get("negated", False)),
                "superseded_by": p.get("superseded_by"),
                "valid_from": p.get("valid_from"), "valid_to": p.get("valid_to"),
                "t_created": p.get("t_created"), "t_expired": p.get("t_expired"),
            })
        return entities, relations

    async def clear_communities(self, space: Optional[str] = None) -> int:
        """Delete existing communities for a space.

        Communities are derived data: re-running detection replaces them rather
        than accumulating stale clusters alongside fresh ones.
        """
        target_space = space or self.space
        comm_ref = self.client._get_table_ref("communities", self.realm)
        args: List[Any] = [self.realm]
        space_clause = ""
        if target_space and target_space != RESERVED_SPACE_ALL:
            args.append(target_space)
            space_clause = " AND space = $2"
        rows = await self.client._fetch(
            f"DELETE FROM {comm_ref} WHERE realm = $1{space_clause} RETURNING id", *args
        )
        return len(rows)

    async def add_community(
        self,
        key: str,
        title: str,
        summary: str,
        embedding: List[float],
        level: int = 0,
        rating: float = 5.0,
        findings: Optional[List[Dict[str, Any]]] = None,
        entity_ids: Optional[List[str]] = None,
        space: Optional[str] = None,
    ) -> Vertex:
        """Store a community report as an embedded vertex, linked to its members."""
        target_space = space or self.space
        payload = {
            "key": key,
            "title": title,
            "summary": summary,
            "level": level,
            "rating": rating,
            "findings": findings or [],
            "size": len(entity_ids or []),
            # Communities are derived data. Recording when they were built lets
            # retrieval warn that a report predates the graph it describes.
            "built_at": datetime.now(timezone.utc).isoformat(),
        }
        vertex = await self.client.add_vertex(
            "communities",
            realm=self.realm,
            space=target_space,
            payload=payload,
            embedding=embedding,
        )
        for entity_id in entity_ids or []:
            await self.client.add_edge(
                "community_members",
                realm=self.realm,
                space=target_space,
                from_id=vertex.id,
                to_id=entity_id,
                relation_type="includes",
                payload={},
                check_cycle=False,
            )
        return vertex

    async def search_similar_communities(
        self, query_vec: List[float], top_k: int = 5, space: Optional[str] = None,
        level: Optional[int] = None,
    ) -> List[Tuple[Vertex, float]]:
        """Vector similarity search over community reports.

        *level* filters inside the search rather than trimming its result, so
        a level-restricted top-k is a genuine top-k even when another level
        dominates the query's neighbourhood.
        """
        where = [("level", "=", int(level))] if level is not None else None
        return await self.client.vector_search(
            "communities",
            realm=self.realm,
            space=space,
            query_vector=query_vec,
            top_k=top_k,
            where=where,
            include_embedding=False,
        )

    async def latest_graph_write(self, space: Optional[str] = None) -> Optional[str]:
        """Most recent write to entities or relations, for staleness checks."""
        target_space = space or self.space
        watermarks = await self.client.table_watermarks(
            ["entities", "relations"],
            realm=self.realm,
            space=target_space,
        )
        latest = max(
            (wm.max_updated_at for wm in watermarks.values() if wm.max_updated_at is not None),
            default=None,
        )
        return latest.isoformat() if latest else None

    async def oldest_community_build(self, space: Optional[str] = None) -> Optional[str]:
        """Earliest ``built_at`` among stored community reports."""
        target_space = space or self.space
        comm = self.client._get_table_ref("communities", self.realm)
        args: List[Any] = [self.realm]
        clause = ""
        if target_space and target_space != RESERVED_SPACE_ALL:
            args.append(target_space)
            clause = " AND space = $2"
        rows = await self.client._fetch(
            f"SELECT min(payload->>'built_at') AS built FROM {comm} WHERE realm = $1{clause}", *args
        )
        return rows[0]["built"] if rows else None

    async def add_community_child(self, parent: Vertex, child: Vertex,
                                  space: Optional[str] = None) -> None:
        await self.client.add_edge(
            "community_children", realm=self.realm,
            from_id=parent.id, to_id=child.id,
            relation_type="has_child", space=space or self.space,
            payload={})

    async def communities_at_level(self, level: int, space: Optional[str] = None):
        """Community vertices at one hierarchy level, via an indexed predicate."""
        return await self.client.find_vertices(
            "communities",
            realm=self.realm,
            space=space or self.space,
            eq_filters={"level": level},
            include_embedding=False,
        )

    async def community_children(self, community_id: str,
                                 space: Optional[str] = None) -> List[str]:
        edges = await self.client.find_edges(
            "community_children",
            realm=self.realm,
            space=space or self.space,
            filters={},
            relation_type="has_child",
            payload_fields=[],
            include_embedding=False,
        )
        return [e.to_id for e in edges if str(e.from_id) == str(community_id)]

    async def entity_retention_stats(self, space: Optional[str] = None) -> List[Dict[str, Any]]:
        """Per-entity signals for retention scoring: retrieval hits, last hit,
        relation degree, creation time, and current archived/dormant flags.

        Hits and last-hit come from the coverage telemetry (retrieval_events);
        degree is counted over relations incident to the entity in either
        direction; entities with no events simply score zero on those terms.
        """
        target_space = space or self.space
        ents = self.client._get_table_ref("entities", self.realm)
        rels = self.client._get_table_ref("relations", self.realm)
        ev = self.client._get_table_ref("retrieval_events", self.realm)
        args: List[Any] = [self.realm]
        clause = ""
        if target_space and target_space != RESERVED_SPACE_ALL:
            args.append(target_space)
            clause = f" AND en.space = ${len(args)}"
        # retrieval_events may not exist if telemetry was never on; the caller
        # (RetentionManager) guarantees it is, but guard with to_regclass so a
        # misconfig raises cleanly rather than as an undefined-table error.
        rows = await self.client._fetch(f"""
            WITH hits AS (
                SELECT x.eid::bigint AS id, count(*) AS hits,
                       max(e.payload->>'ts') AS last_hit
                FROM {ev} e
                JOIN LATERAL jsonb_array_elements_text(e.payload->'entity_ids') AS x(eid) ON true
                WHERE e.realm = $1
                GROUP BY x.eid::bigint
            ), deg AS (
                SELECT id, count(*) AS degree FROM (
                    SELECT from_id AS id FROM {rels} WHERE realm = $1
                    UNION ALL
                    SELECT to_id AS id FROM {rels} WHERE realm = $1
                ) d GROUP BY id
            )
            SELECT en.id,
                   en.payload->>'archived_at' AS archived_at,
                   en.payload->>'dormant_since' AS dormant_since,
                   en.created_at,
                   COALESCE(h.hits, 0) AS hits, h.last_hit,
                   COALESCE(g.degree, 0) AS degree
            FROM {ents} en
            LEFT JOIN hits h ON h.id = en.id
            LEFT JOIN deg g ON g.id = en.id
            WHERE en.realm = $1{clause}
        """, *args)
        return [{"id": str(r["id"]), "archived_at": r["archived_at"],
                 "dormant_since": r["dormant_since"],
                 "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                 "hits": int(r["hits"]), "last_hit": r["last_hit"],
                 "degree": int(r["degree"])} for r in rows]

    async def set_entities_archived(self, entity_ids: List[str], when: str,
                                    space: Optional[str] = None) -> int:
        """Mark entities archived (demotion, not deletion): withheld from
        retrieval and community builds, fully preserved and reversible."""
        if not entity_ids:
            return 0
        ents = self.client._get_table_ref("entities", self.realm)
        ids = [int(i) for i in entity_ids]
        await self.client._execute(
            f"UPDATE {ents} SET payload = jsonb_set(payload, '{{archived_at}}', "
            f"to_jsonb($2::text)) WHERE realm = $1 AND id = ANY($3::bigint[])",
            self.realm, when, ids)
        return len(ids)

    async def clear_entities_archived(self, entity_ids: List[str],
                                      space: Optional[str] = None) -> int:
        """Reverse archiving: an archived entity returns to retrieval."""
        if not entity_ids:
            return 0
        ents = self.client._get_table_ref("entities", self.realm)
        ids = [int(i) for i in entity_ids]
        await self.client._execute(
            f"UPDATE {ents} SET payload = payload - 'archived_at' "
            f"WHERE realm = $1 AND id = ANY($2::bigint[])",
            self.realm, ids)
        return len(ids)

    async def record_retrieval_event(self, mode: str, query_text: str,
                                     entity_ids: List[str], community_ids: List[str],
                                     space: Optional[str] = None) -> None:
        """Best-effort coverage telemetry; the one declared exception to
        fail-loud. Read-side bookkeeping must never fail the query it
        describes, so failures are logged and swallowed."""
        try:
            import hashlib
            if not getattr(self, "_events_table_ready", False):
                # The flag can be turned on after a realm was initialised, and
                # a missing table would otherwise make every event write a
                # silent no-op forever -- the worst failure shape for
                # telemetry. Same lazy-create idiom as the lexical index, and
                # the same catalogue check first: CREATE TABLE here needs
                # CREATE on the schema, which a role that only reads and writes
                # rows does not hold, so a realm whose table already exists
                # must not be made to issue the statement. Without the check
                # this failed quietly -- it is best-effort -- which means the
                # events simply stopped, which is worse than noisy.
                if not await self._relation_exists("retrieval_events"):
                    await self.client.create_vertex_table(
                        "retrieval_events",
                        realm=self.realm,
                        temporal_keys=(),
                        history=False,
                    )
                    await self.client.create_payload_index("retrieval_events",
                                                           realm=self.realm, key="ts")
                self._events_table_ready = True
            await self.client.add_vertex(
                "retrieval_events", realm=self.realm, space=space or self.space,
                payload={
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "mode": mode,
                    "query_sha256": hashlib.sha256(query_text.encode()).hexdigest(),
                    "entity_ids": [str(i) for i in entity_ids],
                    "community_ids": [str(i) for i in community_ids],
                })
        except Exception as e:                                   # noqa: BLE001
            logger.warning("retrieval event write failed (telemetry only): %s", e)

    async def coverage_stats(self, space: Optional[str] = None) -> List[Dict[str, Any]]:
        """Per-community member count, retrieval hits and last hit.

        Hits combine direct community retrieval with entity-level touches
        joined through community_members, so a community counts as explored
        when retrieval reached its members even if no report was returned.
        """
        target_space = space or self.space
        comm = self.client._get_table_ref("communities", self.realm)
        cm = self.client._get_table_ref("community_members", self.realm)
        ev = self.client._get_table_ref("retrieval_events", self.realm)
        args: List[Any] = [self.realm]
        clause = ""
        if target_space and target_space != RESERVED_SPACE_ALL:
            args.append(target_space)
            clause = f" AND c.space = ${len(args)}"
        rows = await self.client._fetch(f"""
            WITH ent_hits AS (
                SELECT cm.from_id AS community_id,
                       count(*) AS hits, max(e.payload->>'ts') AS last_hit
                FROM {ev} e
                JOIN LATERAL jsonb_array_elements_text(e.payload->'entity_ids') AS x(eid) ON true
                JOIN {cm} cm ON cm.realm = e.realm AND cm.to_id = x.eid::bigint
                WHERE e.realm = $1
                GROUP BY cm.from_id
            ), direct_hits AS (
                SELECT x.cid::bigint AS community_id,
                       count(*) AS hits, max(e.payload->>'ts') AS last_hit
                FROM {ev} e
                JOIN LATERAL jsonb_array_elements_text(e.payload->'community_ids') AS x(cid) ON true
                WHERE e.realm = $1
                GROUP BY x.cid::bigint
            ), members AS (
                SELECT cm.from_id AS community_id, count(*) AS members
                FROM {cm} cm WHERE cm.realm = $1 GROUP BY cm.from_id
            )
            SELECT c.id, c.payload->>'title' AS title,
                   COALESCE(m.members, 0) AS members,
                   COALESCE(eh.hits, 0) + COALESCE(dh.hits, 0) AS hits,
                   GREATEST(eh.last_hit, dh.last_hit) AS last_hit
            FROM {comm} c
            LEFT JOIN members m ON m.community_id = c.id
            LEFT JOIN ent_hits eh ON eh.community_id = c.id
            LEFT JOIN direct_hits dh ON dh.community_id = c.id
            WHERE c.realm = $1{clause}
            ORDER BY hits ASC, members DESC
        """, *args)
        return [{"community_id": str(r["id"]), "title": r["title"],
                 "members": int(r["members"]), "retrieval_hits": int(r["hits"]),
                 "last_hit_at": r["last_hit"]} for r in rows]

    async def dark_entities(self, space: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        """Active entities no retrieval event has ever touched: the frontier."""
        target_space = space or self.space
        ents = self.client._get_table_ref("entities", self.realm)
        ev = self.client._get_table_ref("retrieval_events", self.realm)
        args: List[Any] = [self.realm]
        clause = ""
        if target_space and target_space != RESERVED_SPACE_ALL:
            args.append(target_space)
            clause = f" AND en.space = ${len(args)}"
        args.append(limit)
        rows = await self.client._fetch(f"""
            SELECT en.id, en.payload->>'name' AS name
            FROM {ents} en
            WHERE en.realm = $1{clause}
              AND en.payload->>'dormant_since' IS NULL
              AND NOT EXISTS (
                SELECT 1 FROM {ev} e
                JOIN LATERAL jsonb_array_elements_text(e.payload->'entity_ids') AS x(eid) ON true
                WHERE e.realm = en.realm AND x.eid::bigint = en.id)
            ORDER BY en.id ASC LIMIT ${len(args)}
        """, *args)
        return [{"entity_id": str(r["id"]), "name": r["name"]} for r in rows]

    async def entities_changed_since(self, since: str, space: Optional[str] = None,
                                     limit: int = 500, count_only: bool = False):
        """New entities (row creation) and revived entities (revived_at stamp)
        after *since*. Returns (new, revived) as row-dicts, or counts when
        *count_only*."""
        target_space = space or self.space
        ents = self.client._get_table_ref("entities", self.realm)
        # asyncpg types $2 from the timestamptz comparison, so the row-clock
        # predicates need a datetime; the payload-stamp predicates compare the
        # ISO string as text and take `since` unchanged.
        since_dt = datetime.fromisoformat(since.replace("Z", "+00:00"))
        args: List[Any] = [self.realm, since_dt]
        clause = ""
        if target_space and target_space != RESERVED_SPACE_ALL:
            args.append(target_space)
            clause = f" AND space = ${len(args)}"
        if count_only:
            new_n = await self.client._fetch(
                f"SELECT count(*) AS n FROM {ents} WHERE realm = $1 AND created_at > $2::timestamptz{clause}", *args)
            rev_args = [self.realm, since] + args[2:]
            rev_n = await self.client._fetch(
                f"SELECT count(*) AS n FROM {ents} WHERE realm = $1 AND payload->>'revived_at' > $2{clause}", *rev_args)
            return int(new_n[0]["n"]), int(rev_n[0]["n"])
        args.append(limit)
        new_rows = await self.client._fetch(
            f"SELECT id, fqid, payload, created_at FROM {ents} "
            f"WHERE realm = $1 AND created_at > $2::timestamptz{clause} "
            f"ORDER BY created_at ASC LIMIT ${len(args)}", *args)
        rev_args = [self.realm, since] + args[2:]
        rev_rows = await self.client._fetch(
            f"SELECT id, fqid, payload, created_at FROM {ents} "
            f"WHERE realm = $1 AND payload->>'revived_at' > $2{clause} "
            f"ORDER BY payload->>'revived_at' ASC LIMIT ${len(rev_args)}", *rev_args)
        def rows(rs):
            out = []
            for r in rs:
                p = r["payload"] if isinstance(r["payload"], dict) else json.loads(r["payload"])
                out.append({"id": str(r["id"]), "fqid": r["fqid"], "payload": p,
                            "created_at": r["created_at"].isoformat()})
            return out
        return rows(new_rows), rows(rev_rows)

    async def documents_created_since(self, since: str, space: Optional[str] = None,
                                      limit: int = 500, count_only: bool = False):
        """Documents (grouped by doc_key) whose first chunk arrived after
        *since*. Returns (rows, total_count); rows empty when *count_only*."""
        target_space = space or self.space
        docs = self.client._get_table_ref("documents", self.realm)
        since_dt = datetime.fromisoformat(since.replace("Z", "+00:00"))
        args: List[Any] = [self.realm, since_dt]
        clause = ""
        if target_space and target_space != RESERVED_SPACE_ALL:
            args.append(target_space)
            clause = f" AND space = ${len(args)}"
        grouped = (
            f"SELECT payload->>'doc_key' AS doc_key, count(*) AS chunks, "
            f"       min(created_at) AS first_created "
            f"FROM {docs} WHERE realm = $1{clause} "
            f"GROUP BY payload->>'doc_key' "
            f"HAVING min(created_at) > $2::timestamptz")
        n_rows = await self.client._fetch(
            f"SELECT count(*) AS n FROM ({grouped}) g", *args)
        total = int(n_rows[0]["n"])
        if count_only:
            return [], total
        args.append(limit)
        rows = await self.client._fetch(
            grouped + f" ORDER BY min(created_at) ASC LIMIT ${len(args)}", *args)
        return [{"doc_key": r["doc_key"], "chunks": int(r["chunks"]),
                 "first_created": r["first_created"].isoformat()} for r in rows], total

    async def count_communities(self, space: Optional[str] = None) -> int:
        target_space = space or self.space
        comm_ref = self.client._get_table_ref("communities", self.realm)
        args: List[Any] = [self.realm]
        space_clause = ""
        if target_space and target_space != RESERVED_SPACE_ALL:
            args.append(target_space)
            space_clause = " AND space = $2"
        rows = await self.client._fetch(
            f"SELECT count(*) AS n FROM {comm_ref} WHERE realm = $1{space_clause}", *args
        )
        return int(rows[0]["n"]) if rows else 0

    # --------------------------------------------------------------- retrieval

    async def search_similar_entities(self, query_vec: List[float], top_k: int = 5, space: Optional[str] = None) -> List[Tuple[Vertex, float]]:
        """Vector similarity search over entity vertices, optionally scoped by space.

        Dormant entities — those whose last mentioning document was removed — are
        dropped. pgvector cannot filter on a JSONB field, so this over-fetches and
        post-filters rather than pushing the predicate into the query.
        """
        # Both dormant and archived entities are withheld from retrieval.
        # post-graph 1.4.0 filters inside the vector search, so this is a
        # genuine top_k rather than an over-fetch-and-trim that could come
        # back short when withheld entities dominate the neighbourhood.
        where = [("archived_at", "is_null", None)]
        if self.config.exclude_dormant_entities:
            where.append(("dormant_since", "is_null", None))
        return await self.client.vector_search(
            "entities",
            realm=self.realm,
            space=space,
            query_vector=query_vec,
            top_k=top_k,
            where=where,
            include_embedding=False,
        )

    async def search_similar_documents(self, query_vec: List[float], top_k: int = 5, space: Optional[str] = None) -> List[Tuple[Vertex, float]]:
        """Vector similarity search over live (non-tombstoned) document vertices, optionally scoped by space."""
        return await self.client.vector_search(
            "documents",
            realm=self.realm,
            space=space,
            query_vector=query_vec,
            top_k=top_k,
            where=[("tombstoned_at", "is_null", None)],
            include_embedding=False,
        )

    async def get_relation_endpoints(self, edge: Edge) -> Tuple[Optional[Vertex], Optional[Vertex]]:
        """Resolve the source and target entity vertices of a relation edge."""
        from_v = await self.client.get_vertex(
            "entities", realm=self.realm, vertex_id=edge.from_id, include_embedding=False
        )
        to_v = await self.client.get_vertex(
            "entities", realm=self.realm, vertex_id=edge.to_id, include_embedding=False
        )
        return from_v, to_v

    async def get_neighbors(
        self,
        entity_id: str,
        space: Optional[str] = None,
        include_dormant: bool = False,
        direction: str = "out",
    ) -> List[Tuple[Edge, Vertex]]:
        """Get 1-hop relationships and adjacent entities, scoped by space.

        ``direction`` may be ``'out'`` (default), ``'in'``, or ``'both'``.
        Space scoping matters here: without it, traversal from a matched entity
        walks into other tenants' spaces even though the vector search that found
        the entity was correctly scoped.
        """
        if direction not in ("out", "in", "both"):
            raise ValueError(f"direction must be 'out', 'in', or 'both', not {direction!r}")
        vertex = await self.client.get_vertex(
            "entities",
            realm=self.realm,
            vertex_id=entity_id,
            payload_fields=[],
            include_embedding=False,
        )
        if not vertex:
            return []
        raw_neighbors = await self.client.get_neighbors(
            realm=self.realm,
            vertex_table="entities",
            vertex_id=str(entity_id),
            edge_tables=["relations"],
            direction=direction,
        )
        target_space = space or self.space
        results: List[Tuple[Edge, Vertex]] = []
        seen_edge_ids: Set[str] = set()
        for neighbor_vertex, edge in raw_neighbors:
            if str(edge.id) in seen_edge_ids:
                continue
            if target_space and target_space != RESERVED_SPACE_ALL:
                if (edge.space or "default") != target_space or (
                    neighbor_vertex.space or "default"
                ) != target_space:
                    continue
            if not include_dormant and (edge.payload or {}).get("dormant_since"):
                continue
            seen_edge_ids.add(str(edge.id))
            results.append((edge, neighbor_vertex))
        return results

    async def get_neighborhood(
        self,
        entity_id: str,
        max_hops: int = 1,
        space: Optional[str] = None,
        as_of: Optional[str] = None,
        include_superseded: bool = False,
        relation_types: Optional[List[str]] = None,
        max_edges: int = 200,
        include_dormant: bool = False,
        direction: str = "out",
    ) -> List[Tuple[Edge, Vertex, Vertex, int]]:
        """Relations reachable within ``max_hops`` of an entity, with endpoints.

        One hop answers "what is said about X". Chain questions — how a programme
        came to drive cash burn — need the edges between X's neighbours too, and
        those are never adjacent to X.

        Filtering happens inside the walk rather than afterwards, so a path is
        never routed *through* a superseded or out-of-period edge to reach
        something that would otherwise look current. Filtering the result set
        instead would leave exactly those laundered paths behind.

        Fan-out is the danger: on a dense graph three hops from one entity
        reaches tens of thousands of edges, which is noise rather than context.
        ``max_edges`` caps that, preferring the closest hops.
        """
        if direction not in ("out", "in", "both"):
            raise ValueError(f"direction must be 'out', 'in', or 'both', not {direction!r}")

        if max_hops <= 1:
            anchor = await self.client.get_vertex(
                "entities", realm=self.realm, vertex_id=entity_id, include_embedding=False
            )
            if anchor is None:
                return []
            out_1hop: List[Tuple[Edge, Vertex, Vertex, int]] = []
            at_key = date_sort_key(as_of) if as_of else None
            for edge, neighbor in await self.get_neighbors(
                entity_id, space=space, include_dormant=include_dormant, direction=direction
            ):
                p = edge.payload or {}
                if not include_superseded and p.get("superseded_by"):
                    continue
                if relation_types and edge.relation_type not in relation_types:
                    continue
                if at_key is not None:
                    vf, vt = p.get("valid_from"), p.get("valid_to")
                    if vf and date_sort_key(vf) > at_key:
                        continue
                    if vt and date_sort_key(vt) < at_key:
                        continue
                # Preserve true subject -> object orientation regardless of
                # whether the walk reached the edge outward or inward.
                if str(edge.from_id) == str(anchor.id):
                    src_v, tgt_v = anchor, neighbor
                else:
                    src_v, tgt_v = neighbor, anchor
                out_1hop.append((edge, src_v, tgt_v, 1))
                if len(out_1hop) >= max_edges:
                    break
            return out_1hop

        target_space = space or self.space
        rows = await self.client.traverse(
            realm=self.realm,
            start_table="entities",
            start_id=str(entity_id),
            edge_tables=["relations"],
            max_depth=max_hops,
            direction=direction,
            relation_types=relation_types,
            as_of=as_of,
            # Dormancy is filtered inside the walk for the same reason
            # supersession is: a path routed *through* a retired relation
            # launders it into a live-looking result.
            payload_null_keys=(
                ([] if include_superseded else ["superseded_by"])
                + ([] if include_dormant else ["dormant_since"])
            ) or None,
            space=None if target_space == RESERVED_SPACE_ALL else target_space,
        )

        # Closest hops first, so truncation drops the most tenuous connections.
        # The hop number travels with each edge: downstream ranking sorts on it,
        # and without it a distant edge indexed later would displace an adjacent
        # one purely on assertion time.
        edge_ids: List[str] = []
        hop_of: Dict[str, int] = {}
        for row in sorted(rows, key=lambda r: r["depth"]):
            for i, eid in enumerate(row.get("edge_ids") or [], start=1):
                if eid not in hop_of:
                    hop_of[eid] = i
                    edge_ids.append(eid)
            if len(edge_ids) >= max_edges:
                break
        edge_ids = edge_ids[:max_edges]
        loaded = await self.get_relations_by_ids(edge_ids, include_dormant=include_dormant)
        return [(e, s, t, hop_of.get(e.id, 1)) for e, s, t in loaded]

    async def get_relations_by_ids(self, edge_ids: List[str],
                                   include_dormant: bool = False) -> List[Tuple[Edge, Vertex, Vertex]]:
        """Load relations and both endpoint vertices in two batched queries over one read session.

        Traversal returns identifiers; synthesis needs names and descriptions.
        Fetching each edge and vertex individually would issue thousands of round
        trips on a wide neighbourhood.
        """
        if not edge_ids:
            return []
        async with self.client.reading() as ro:
            edges = await ro.get_edges_by_ids(
                "relations",
                realm=self.realm,
                edge_ids=edge_ids,
                include_embedding=False,
            )
            if not include_dormant:
                edges = [
                    e for e in edges
                    if (e.payload or {}).get("dormant_since") is None
                ]
            wanted = {e.from_id for e in edges} | {e.to_id for e in edges}
            if not wanted:
                return []
            ents = await ro.get_vertices_by_ids(
                "entities",
                realm=self.realm,
                vertex_ids=list(wanted),
                include_embedding=False,
            )
        vertices = {v.id: v for v in ents}
        out = []
        for edge in edges:
            src, tgt = vertices.get(edge.from_id), vertices.get(edge.to_id)
            if src and tgt:
                out.append((edge, src, tgt))
        return out

    @staticmethod
    def _row_to_vertex(row) -> Vertex:
        payload = row["payload"]
        return Vertex(
            id=str(row["id"]), realm=row["realm"], space=row["space"],
            payload=json.loads(payload) if isinstance(payload, str) else (payload or {}),
            created_at=row["created_at"], updated_at=row["updated_at"],
            table_name="entities",
        )

    @staticmethod
    def _row_to_edge(row) -> Edge:
        # updated_at carries the assertion time that ranks contradicting facts
        # newest-first, so it must survive the round trip from SQL.
        payload = row["payload"]
        return Edge(
            id=str(row["id"]), realm=row["realm"], space=row["space"],
            from_id=str(row["from_id"]), to_id=str(row["to_id"]),
            relation_type=row["relation_type"],
            payload=json.loads(payload) if isinstance(payload, str) else (payload or {}),
            created_at=row["created_at"], updated_at=row["updated_at"],
            table_name="relations",
        )

    async def get_all_relations(self, limit: int = 50, space: Optional[str] = None,
                                include_dormant: bool = False) -> List[Tuple[Edge, Vertex, Vertex]]:
        """Fetch relations with their source and target entity vertices, scoped by space.

        Returns list of (edge, from_vertex, to_vertex) tuples.
        """
        target_space = space or self.space
        entities = await self.client.get_vertices(
            "entities",
            realm=self.realm,
            space=target_space if target_space != RESERVED_SPACE_ALL else RESERVED_SPACE_ALL,
            include_embedding=False,
        )

        results = []
        for entity in entities:
            if len(results) >= limit:
                break
            for edge, neighbor in await self.get_neighbors(
                    entity.id, space=target_space, include_dormant=include_dormant):
                if len(results) >= limit:
                    break
                results.append((edge, entity, neighbor))
        return results

    # ------------------------------------------------- per-document statistics

    def _require_space(self, space: Optional[str]) -> str:
        """Resolve the space for a per-document read, or refuse.

        Space scoping is the tenant boundary. ``RAGConfig.space`` always
        resolves to something, so the reachable failure is not an absent space
        but an explicit ``RESERVED_SPACE_ALL``: the cross-space escape hatch
        that other reads accept is refused here, because these methods resolve
        a caller-supplied key rather than returning whatever matches.
        """
        target = space or self.space
        if not target or target == RESERVED_SPACE_ALL:
            raise ValueError(
                f"A concrete space is required for per-document reads, not "
                f"{target!r}. A document key is supplied by a caller, and resolving "
                f"one across every space would return another tenant's document "
                f"under the key this one asked for."
            )
        return target

    async def documents_stats(self, doc_keys: Optional[List[str]] = None,
                              space: Optional[str] = None) -> Dict[str, DocumentStats]:
        """Rollups for many documents in two round trips, whatever the count.

        This is the call a document registry renders its table from, so it is
        set-based by construction: two ``GROUP BY`` queries over the whole key
        list rather than a loop issuing queries per document. The chunk and
        entity families share one query because the entity join multiplies chunk
        rows, so the chunk rollup has to be aggregated in its own CTE first.

        Keys that match nothing come back as zeroed stats with ``found`` false,
        so a caller can render a row for every key it asked about without
        having to reconcile a shorter result against its input. When
        ``doc_keys`` is omitted (``None``), discovers all distinct ``doc_key``
        values currently stored in *space*.
        """
        target_space = self._require_space(space)
        if doc_keys is None:
            doc_vertices = await self.client.find_vertices(
                "documents",
                realm=self.realm,
                space=target_space,
                payload_fields=["doc_key"],
                include_embedding=False,
            )
            doc_keys = list(
                dict.fromkeys(
                    str((v.payload or {}).get("doc_key"))
                    for v in doc_vertices
                    if (v.payload or {}).get("doc_key")
                )
            )
        out: Dict[str, DocumentStats] = {k: DocumentStats(doc_key=k) for k in doc_keys}
        if not doc_keys:
            return out
        docs_ref = self.client._get_table_ref("documents", self.realm)
        ments_ref = self.client._get_table_ref("doc_mentions", self.realm)
        ents_ref = self.client._get_table_ref("entities", self.realm)
        rels_ref = self.client._get_table_ref("relations", self.realm)
        keys = [str(k) for k in doc_keys]

        rows = await self.client._fetch(
            f"WITH dc AS ( "
            f"  SELECT id, payload->>'doc_key' AS doc_key, payload->>'text' AS text, created_at "
            f"  FROM {docs_ref} "
            f"  WHERE realm = $1 AND space = $2 AND payload->>'doc_key' = ANY($3::text[]) "
            f"), chunk_roll AS ( "
            f"  SELECT doc_key, count(*) AS chunks, "
            f"         COALESCE(sum(length(COALESCE(text, ''))), 0) AS chunk_bytes, "
            f"         min(created_at) AS first_indexed_at, max(created_at) AS last_indexed_at "
            f"  FROM dc GROUP BY doc_key "
            f"), ent_roll AS ( "
            f"  SELECT dc.doc_key, "
            f"         count(DISTINCT m.to_id) AS entities_mentioned, "
            f"         count(DISTINCT m.to_id) FILTER "
            f"           (WHERE (e.payload->>'dormant_since') IS NULL) AS entities_current, "
            f"         count(DISTINCT m.to_id) FILTER "
            f"           (WHERE (e.payload->>'dormant_since') IS NOT NULL) AS entities_dormant "
            f"  FROM dc "
            f"  JOIN {ments_ref} m ON m.realm = $1 AND m.from_id = dc.id "
            f"  JOIN {ents_ref} e ON e.realm = $1 AND e.id = m.to_id "
            f"  GROUP BY dc.doc_key "
            f") "
            f"SELECT c.doc_key, c.chunks, c.chunk_bytes, c.first_indexed_at, c.last_indexed_at, "
            f"       COALESCE(er.entities_mentioned, 0) AS entities_mentioned, "
            f"       COALESCE(er.entities_current, 0) AS entities_current, "
            f"       COALESCE(er.entities_dormant, 0) AS entities_dormant "
            f"FROM chunk_roll c LEFT JOIN ent_roll er ON er.doc_key = c.doc_key",
            self.realm, target_space, keys,
        )
        for r in rows:
            key = r["doc_key"]
            if key not in out:
                continue
            stats = out[key]
            stats.found = True
            stats.chunks = int(r["chunks"] or 0)
            stats.chunk_bytes = int(r["chunk_bytes"] or 0)
            stats.entities_mentioned = int(r["entities_mentioned"] or 0)
            stats.entities_current = int(r["entities_current"] or 0)
            stats.entities_dormant = int(r["entities_dormant"] or 0)
            stats.first_indexed_at = _as_iso(r["first_indexed_at"])
            stats.last_indexed_at = _as_iso(r["last_indexed_at"])

        rel_rows = await self.client._fetch(
            f"WITH dc AS ( "
            f"  SELECT id, payload->>'doc_key' AS doc_key FROM {docs_ref} "
            f"  WHERE realm = $1 AND space = $2 AND payload->>'doc_key' = ANY($3::text[]) "
            f") "
            f"SELECT dc.doc_key, count(DISTINCT r.id) AS relations "
            f"FROM {rels_ref} r "
            f"JOIN LATERAL jsonb_array_elements_text(r.payload->'sources') AS s(val) ON TRUE "
            f"JOIN dc ON dc.id::text = s.val "
            f"WHERE r.realm = $1 AND r.space = $2 "
            f"GROUP BY dc.doc_key",
            self.realm, target_space, keys,
        )
        for r in rel_rows:
            if r["doc_key"] in out:
                out[r["doc_key"]].relations = int(r["relations"] or 0)
        return out

    async def document_stats(self, doc_key: str, space: Optional[str] = None) -> DocumentStats:
        """Rollup for one document. Absent documents return zeros, not an error.

        ``relations`` counts what this document *contributed*, which is a fact
        about provenance and does not change when a relation later goes
        dormant. Entities carry a current/dormant split because a registry row
        wants to show both; relations report contribution only.
        """
        got = await self.documents_stats([doc_key], space=space)
        return got.get(doc_key, DocumentStats(doc_key=doc_key))

    async def document_graph(self, doc_key: str, space: Optional[str] = None,
                             max_entities: int = 500,
                             max_relations: int = 1000) -> Dict[str, Any]:
        """The subgraph one document contributed, for a drill-down view.

        Caps are explicit and reported. A view that silently stopped at 500
        entities would read as a complete picture of the document, which is a
        worse failure than an obviously truncated one --- so each list carries
        its own flag and the caller can say so.
        """
        target_space = self._require_space(space)
        docs_ref = self.client._get_table_ref("documents", self.realm)
        ments_ref = self.client._get_table_ref("doc_mentions", self.realm)
        ents_ref = self.client._get_table_ref("entities", self.realm)
        rels_ref = self.client._get_table_ref("relations", self.realm)

        ent_rows = await self.client._fetch(
            f"WITH dc AS ( "
            f"  SELECT id FROM {docs_ref} "
            f"  WHERE realm = $1 AND space = $2 AND payload->>'doc_key' = $3 "
            f") "
            f"SELECT DISTINCT e.id, e.payload FROM dc "
            f"JOIN {ments_ref} m ON m.realm = $1 AND m.from_id = dc.id "
            f"JOIN {ents_ref} e ON e.realm = $1 AND e.id = m.to_id "
            f"ORDER BY e.id LIMIT $4",
            self.realm, target_space, doc_key, int(max_entities) + 1,
        )
        rel_rows = await self.client._fetch(
            f"WITH dc AS ( "
            f"  SELECT id FROM {docs_ref} "
            f"  WHERE realm = $1 AND space = $2 AND payload->>'doc_key' = $3 "
            f") "
            f"SELECT DISTINCT r.id, r.from_id, r.to_id, r.relation_type, r.payload, "
            f"       a.payload->>'name' AS from_name, b.payload->>'name' AS to_name "
            f"FROM {rels_ref} r "
            f"JOIN LATERAL jsonb_array_elements_text(r.payload->'sources') AS s(val) ON TRUE "
            f"JOIN dc ON dc.id::text = s.val "
            f"JOIN {ents_ref} a ON a.realm = $1 AND a.id = r.from_id "
            f"JOIN {ents_ref} b ON b.realm = $1 AND b.id = r.to_id "
            f"WHERE r.realm = $1 AND r.space = $2 "
            f"ORDER BY r.id LIMIT $4",
            self.realm, target_space, doc_key, int(max_relations) + 1,
        )

        def payload_of(row):
            raw = row["payload"]
            return raw if isinstance(raw, dict) else json.loads(raw or "{}")

        ent_trunc = len(ent_rows) > max_entities
        rel_trunc = len(rel_rows) > max_relations
        entities = []
        for r in ent_rows[:max_entities]:
            pl = payload_of(r)
            entities.append({
                "id": str(r["id"]),
                "name": pl.get("name"),
                "type": pl.get("type"),
                "dormant": pl.get("dormant_since") is not None,
                "dormant_since": pl.get("dormant_since"),
            })
        relations = []
        for r in rel_rows[:max_relations]:
            pl = payload_of(r)
            relations.append({
                "id": str(r["id"]),
                "from_id": str(r["from_id"]), "from_name": r["from_name"],
                "to_id": str(r["to_id"]), "to_name": r["to_name"],
                "type": r["relation_type"],
                "description": pl.get("description", ""),
                "confidence": pl.get("confidence"),
                "negated": bool(pl.get("negated", False)),
                "dormant": pl.get("dormant_since") is not None,
            })
        return {
            "doc_key": doc_key,
            "entities": entities,
            "relations": relations,
            "truncated": ent_trunc or rel_trunc,
            "entities_truncated": ent_trunc,
            "relations_truncated": rel_trunc,
        }

    # ------------------------------------------------------------------ concepts

    def _validated_concept_scope(self) -> str:
        scope = (self.config.concept_scope or "space").strip().lower()
        if scope not in ("space", "realm"):
            raise ValueError(
                f"Invalid concept_scope {self.config.concept_scope!r}. Expected 'space' or 'realm'."
            )
        return scope

    def resolve_concept_space(self, space: Optional[str] = None) -> str:
        """Target space where Concept vertices and concept edges live."""
        if self._validated_concept_scope() == "realm":
            return CONCEPT_REALM_SPACE
        return space or self.space

    def resolve_concept_data_space(self, space: Optional[str] = None) -> str:
        """Target space for base-graph entities, relations, and communities grounded to concepts."""
        if self._validated_concept_scope() == "realm":
            return RESERVED_SPACE_ALL
        return space or self.space

    @staticmethod
    def vertex_to_concept(vertex: Vertex) -> Concept:
        """Convert a stored ``concepts`` Vertex into a typed :class:`Concept`."""
        p = vertex.payload or {}
        raw_dossier = p.get("dossier")
        dossier = (
            ConceptDossier.model_validate(raw_dossier)
            if isinstance(raw_dossier, dict)
            else None
        )
        raw_tel = p.get("telemetry")
        telemetry = (
            ConceptTelemetry.model_validate(raw_tel)
            if isinstance(raw_tel, dict)
            else ConceptTelemetry()
        )
        raw_slots = p.get("slots") or []
        slots = [
            ConceptSlot.model_validate(s)
            for s in raw_slots
            if isinstance(s, dict)
        ]
        return Concept(
            id=str(vertex.id),
            name=str(p.get("name") or ""),
            aliases=list(p.get("aliases") or []),
            kind=str(p.get("kind") or "taxonomic"),
            definition=str(p.get("definition") or ""),
            scope_in=str(p.get("scope_in") or ""),
            scope_out=str(p.get("scope_out") or ""),
            origin=str(p.get("origin") or "induced"),
            locked=bool(p.get("locked", False)),
            depth=int(p.get("depth") or 0),
            dirty=bool(p.get("dirty", True)),
            synthesized_at=p.get("synthesized_at"),
            dormant_since=p.get("dormant_since"),
            slots=slots,
            dossier=dossier,
            telemetry=telemetry,
            space=getattr(vertex, "space", None),
        )

    @staticmethod
    def _merge_slots(
        existing: Sequence[Dict[str, Any]],
        incoming: Sequence[ConceptSlot],
    ) -> List[Dict[str, Any]]:
        by_name: Dict[str, Dict[str, Any]] = {}
        for raw in existing:
            if isinstance(raw, dict) and raw.get("name"):
                by_name[str(raw["name"]).strip().lower()] = dict(raw)
        for slot in incoming:
            key = slot.name.strip().lower()
            if not key:
                continue
            cur = by_name.get(key)
            if cur is None:
                by_name[key] = slot.model_dump()
            else:
                # Seeded slots keep required/origin priority while merging predicates.
                preds = list(dict.fromkeys(list(cur.get("predicates") or []) + list(slot.predicates)))
                cur["predicates"] = preds
                if slot.origin == "seeded":
                    cur["origin"] = "seeded"
                    cur["required"] = bool(slot.required)
                    cur["cardinality"] = slot.cardinality
                    if slot.expected_range_concept:
                        cur["expected_range_concept"] = slot.expected_range_concept
                    if slot.description:
                        cur["description"] = slot.description
                else:
                    if not cur.get("expected_range_concept") and slot.expected_range_concept:
                        cur["expected_range_concept"] = slot.expected_range_concept
                    if not cur.get("description") and slot.description:
                        cur["description"] = slot.description
                    if cur.get("origin") != "seeded":
                        cur["required"] = bool(cur.get("required") or slot.required)
                by_name[key] = cur
        return list(by_name.values())

    @staticmethod
    def _merge_aliases(existing: Sequence[str], incoming: Sequence[str], canonical_name: str) -> List[str]:
        seen: Set[str] = {canonical_name.strip().lower()}
        merged: List[str] = []
        for raw in list(existing) + list(incoming):
            cleaned = (raw or "").strip()
            low = cleaned.lower()
            if cleaned and low not in seen:
                seen.add(low)
                merged.append(cleaned)
        return merged

    async def list_concepts(
        self,
        space: Optional[str] = None,
        *,
        include_dormant: bool = False,
        kind: Optional[str] = None,
        origin: Optional[str] = None,
        dirty_only: bool = False,
        include_embedding: bool = False,
        limit: int = 500,
    ) -> List[Vertex]:
        """List stored concept vertices in the resolved concept space."""
        c_space = self.resolve_concept_space(space)
        vertices = await self.client.get_vertices(
            "concepts",
            realm=self.realm,
            space=c_space,
            limit=limit,
            include_embedding=include_embedding,
        )
        out: List[Vertex] = []
        for v in vertices:
            p = v.payload or {}
            if not include_dormant and p.get("dormant_since") is not None:
                continue
            if kind is not None and (p.get("kind") or "").lower() != kind.lower():
                continue
            if origin is not None and (p.get("origin") or "").lower() != origin.lower():
                continue
            if dirty_only and not bool(p.get("dirty", True)):
                continue
            out.append(v)
        return out

    async def find_concept_by_name(
        self,
        name: str,
        space: Optional[str] = None,
        *,
        include_dormant: bool = True,
        include_embedding: bool = False,
    ) -> Optional[Vertex]:
        """Resolve a concept by canonical name or case-insensitive alias."""
        target = (name or "").strip().lower()
        if not target:
            return None
        concepts = await self.list_concepts(
            space=space,
            include_dormant=include_dormant,
            include_embedding=include_embedding,
        )
        alias_match: Optional[Vertex] = None
        for v in concepts:
            p = v.payload or {}
            cname = str(p.get("name") or "").strip().lower()
            if cname == target:
                return v
            if alias_match is None:
                for alias in p.get("aliases") or []:
                    if str(alias).strip().lower() == target:
                        alias_match = v
                        break
        return alias_match

    async def get_concept_by_id(
        self,
        concept_id: str,
        *,
        include_dormant: bool = True,
        include_embedding: bool = False,
    ) -> Optional[Vertex]:
        """Fetch a single concept vertex by ID."""
        v = await self.client.get_vertex(
            "concepts",
            realm=self.realm,
            vertex_id=str(concept_id),
            include_embedding=include_embedding,
        )
        if v is None:
            return None
        if not include_dormant and (v.payload or {}).get("dormant_since") is not None:
            return None
        return v

    async def resolve_concept(
        self,
        name_or_id: str,
        space: Optional[str] = None,
        *,
        include_dormant: bool = True,
    ) -> Optional[Vertex]:
        """Resolve a concept by either numeric/string vertex ID or canonical name/alias."""
        raw = str(name_or_id or "").strip()
        if not raw:
            return None
        if raw.isdigit():
            by_id = await self.get_concept_by_id(raw, include_dormant=include_dormant)
            if by_id is not None:
                return by_id
        return await self.find_concept_by_name(
            raw, space=space, include_dormant=include_dormant
        )

    async def upsert_concept(
        self,
        concept: Concept,
        embedding: List[float],
        space: Optional[str] = None,
    ) -> Vertex:
        """Create or update a Concept vertex, honoring ``locked=True`` on seeded concepts."""
        c_space = self.resolve_concept_space(space)
        canonical = (concept.name or "").strip()
        if not canonical:
            raise ValueError("Concept name must be non-empty.")

        existing = await self.find_concept_by_name(
            canonical, space=space, include_dormant=True
        )
        if existing is not None:
            cur = dict(existing.payload or {})
            cur_locked = bool(cur.get("locked", False))
            is_seeded_update = concept.origin == "seeded"
            cur_name = str(cur.get("name") or canonical)
            extra_aliases = list(concept.aliases)
            if canonical.lower() != cur_name.lower():
                extra_aliases.append(canonical)
            merged_aliases = self._merge_aliases(
                cur.get("aliases") or [], extra_aliases, cur_name
            )
            cur["aliases"] = merged_aliases

            if not cur_locked or is_seeded_update:
                if concept.definition:
                    cur["definition"] = concept.definition
                if concept.scope_in:
                    cur["scope_in"] = concept.scope_in
                if concept.scope_out:
                    cur["scope_out"] = concept.scope_out
                if concept.kind:
                    cur["kind"] = concept.kind
                if is_seeded_update:
                    cur["origin"] = "seeded"
                    cur["locked"] = bool(concept.locked)
            else:
                # Locked seeded concept: preserve user-curated definition, scope, kind, and lock.
                if cur.get("origin") == "seeded" and concept.origin == "induced":
                    cur["origin"] = "seeded"

            if concept.slots:
                cur["slots"] = self._merge_slots(cur.get("slots") or [], concept.slots)
            if is_seeded_update:
                cur["dormant_since"] = None
            if concept.dossier is not None:
                cur["dossier"] = concept.dossier.model_dump()
                cur["synthesized_at"] = concept.synthesized_at or _utc_now()
            cur["dirty"] = bool(concept.dirty) if concept.dossier is None else False
            updated = await self.client.update_vertex(
                "concepts",
                realm=self.realm,
                vertex_id=existing.id,
                payload=cur,
                embedding=embedding,
                replace=True,
            )
            return updated or existing

        payload: Dict[str, Any] = {
            "name": canonical,
            "aliases": self._merge_aliases([], concept.aliases, canonical),
            "kind": concept.kind or "taxonomic",
            "definition": concept.definition or "",
            "scope_in": concept.scope_in or "",
            "scope_out": concept.scope_out or "",
            "origin": concept.origin or "seeded",
            "locked": bool(concept.locked),
            "depth": int(concept.depth or 0),
            "dirty": bool(concept.dirty),
            "synthesized_at": concept.synthesized_at,
            "dormant_since": None,
            "slots": [s.model_dump() for s in concept.slots],
            "dossier": concept.dossier.model_dump() if concept.dossier is not None else None,
            "telemetry": concept.telemetry.model_dump(),
        }
        return await self.client.add_vertex(
            "concepts",
            realm=self.realm,
            space=c_space,
            payload=payload,
            embedding=embedding,
        )

    async def search_similar_concepts(
        self,
        query_vec: List[float],
        top_k: int = 5,
        space: Optional[str] = None,
        *,
        include_dormant: bool = False,
    ) -> List[Tuple[Vertex, float]]:
        """Vector similarity search over Concept vertices."""
        c_space = self.resolve_concept_space(space)
        where = None if include_dormant else [("dormant_since", "is_null", None)]
        return await self.client.vector_search(
            "concepts",
            realm=self.realm,
            space=c_space,
            query_vector=query_vec,
            top_k=top_k,
            where=where,
            include_embedding=False,
        )

    async def search_concepts_lexical(
        self,
        terms: Sequence[str],
        top_k: int = 5,
        space: Optional[str] = None,
        *,
        include_dormant: bool = False,
    ) -> List[Vertex]:
        """Case-insensitive lexical match over Concept names and aliases."""
        cleaned_terms = [t.strip().lower() for t in terms if t and t.strip()]
        if not cleaned_terms:
            return []
        concepts = await self.list_concepts(space=space, include_dormant=include_dormant)
        scored: List[Tuple[int, Vertex]] = []
        for v in concepts:
            p = v.payload or {}
            names = [str(p.get("name") or "").lower()] + [
                str(a).lower() for a in (p.get("aliases") or [])
            ]
            score = 0
            for term in cleaned_terms:
                for n in names:
                    if not n:
                        continue
                    if term == n:
                        score += 3
                    elif term in n or n in term:
                        score += 1
            if score > 0:
                scored.append((score, v))
        scored.sort(key=lambda item: (-item[0], str((item[1].payload or {}).get("name") or "")))
        return [v for _, v in scored[:top_k]]

    async def _upsert_concept_edge(
        self,
        table_name: str,
        *,
        from_id: str,
        to_id: str,
        relation_type: str,
        payload: Dict[str, Any],
        space: str,
        check_cycle: bool = False,
    ) -> Edge:
        """Idempotently add or replace a concept edge matching (from_id, to_id, relation_type)."""
        existing_edges = await self.client.get_edges(
            table_name,
            realm=self.realm,
            space=space,
            relation_type=relation_type,
            include_embedding=False,
        )
        for edge in existing_edges:
            if str(edge.from_id) == str(from_id) and str(edge.to_id) == str(to_id):
                await self.client.delete_edge(table_name, realm=self.realm, edge_id=edge.id)
                break
        return await self.client.add_edge(
            table_name,
            realm=self.realm,
            space=space,
            from_id=str(from_id),
            to_id=str(to_id),
            relation_type=relation_type,
            payload=payload,
            check_cycle=check_cycle,
        )

    async def link_concept_hierarchy(
        self,
        child_id: str,
        parent_id: str,
        relation_type: str = "is_a",
        *,
        confidence: float = 1.0,
        rationale: str = "",
        origin: str = "seeded",
        space: Optional[str] = None,
    ) -> Edge:
        """Add a strictly acyclic hierarchical edge (child -> parent) in ``concept_hierarchy``."""
        rel = (relation_type or "").strip().lower()
        if rel not in CONCEPT_HIERARCHY_RELATIONS:
            raise ValueError(
                f"Invalid hierarchy relation {relation_type!r}. "
                f"Expected one of {CONCEPT_HIERARCHY_RELATIONS}."
            )
        if str(child_id) == str(parent_id):
            raise ValueError("Cannot link a concept hierarchically to itself.")
        c_space = self.resolve_concept_space(space)
        return await self._upsert_concept_edge(
            "concept_hierarchy",
            from_id=str(child_id),
            to_id=str(parent_id),
            relation_type=rel,
            payload={
                "confidence": float(confidence),
                "rationale": rationale or "",
                "origin": origin or "seeded",
            },
            space=c_space,
            check_cycle=True,
        )

    async def link_concept_association(
        self,
        from_id: str,
        to_id: str,
        relation_type: str,
        *,
        confidence: float = 1.0,
        rationale: str = "",
        origin: str = "seeded",
        space: Optional[str] = None,
    ) -> Edge:
        """Add a lateral semantic association edge in ``concept_associations``."""
        rel = (relation_type or "").strip().lower()
        if rel not in CONCEPT_ASSOCIATION_RELATIONS:
            raise ValueError(
                f"Invalid association relation {relation_type!r}. "
                f"Expected one of {CONCEPT_ASSOCIATION_RELATIONS}."
            )
        if rel == "relates_to" and not (rationale or "").strip():
            raise ValueError(
                "Association 'relates_to' requires a non-empty rationale explaining the connection."
            )
        if str(from_id) == str(to_id):
            raise ValueError("Cannot associate a concept with itself.")
        c_space = self.resolve_concept_space(space)
        return await self._upsert_concept_edge(
            "concept_associations",
            from_id=str(from_id),
            to_id=str(to_id),
            relation_type=rel,
            payload={
                "confidence": float(confidence),
                "rationale": (rationale or "").strip(),
                "origin": origin or "seeded",
            },
            space=c_space,
            check_cycle=False,
        )

    async def _mark_concept_dirty(self, concept_id: str, *, revive: bool = False) -> None:
        v = await self.get_concept_by_id(concept_id, include_dormant=True)
        if v is None:
            return
        payload = dict(v.payload or {})
        changed = not bool(payload.get("dirty", False))
        payload["dirty"] = True
        if revive and payload.get("dormant_since") is not None:
            payload["dormant_since"] = None
            changed = True
        if changed:
            await self.client.update_vertex(
                "concepts",
                realm=self.realm,
                vertex_id=v.id,
                payload=payload,
                replace=True,
            )

    async def ground_entity_to_concept(
        self,
        entity_id: str,
        concept_id: str,
        relation_type: str = "instance_of",
        *,
        confidence: float = 1.0,
        rationale: str = "",
        origin: str = "induced",
        space: Optional[str] = None,
    ) -> Edge:
        """Attach an entity vertex to a Concept via ``entity_concepts``."""
        rel = (relation_type or "").strip().lower()
        if rel not in ENTITY_CONCEPT_RELATIONS:
            raise ValueError(
                f"Invalid entity grounding relation {relation_type!r}. "
                f"Expected one of {ENTITY_CONCEPT_RELATIONS}."
            )
        c_space = self.resolve_concept_space(space)
        edge = await self._upsert_concept_edge(
            "entity_concepts",
            from_id=str(entity_id),
            to_id=str(concept_id),
            relation_type=rel,
            payload={
                "confidence": float(confidence),
                "rationale": (rationale or "").strip(),
                "origin": origin or "induced",
            },
            space=c_space,
            check_cycle=False,
        )
        await self._mark_concept_dirty(str(concept_id), revive=True)
        return edge

    async def ground_relation_to_concept(
        self,
        relation_id: str,
        concept_id: str,
        relation_type: str = "supports",
        *,
        confidence: float = 1.0,
        rationale: str = "",
        origin: str = "induced",
        space: Optional[str] = None,
    ) -> Edge:
        """Attach a relation edge to a Concept via ``relation_concepts``."""
        rel = (relation_type or "").strip().lower()
        if rel not in RELATION_CONCEPT_RELATIONS:
            raise ValueError(
                f"Invalid relation grounding stance {relation_type!r}. "
                f"Expected one of {RELATION_CONCEPT_RELATIONS}."
            )
        c_space = self.resolve_concept_space(space)
        edge = await self._upsert_concept_edge(
            "relation_concepts",
            from_id=str(relation_id),
            to_id=str(concept_id),
            relation_type=rel,
            payload={
                "confidence": float(confidence),
                "rationale": (rationale or "").strip(),
                "origin": origin or "induced",
            },
            space=c_space,
            check_cycle=False,
        )
        await self._mark_concept_dirty(str(concept_id), revive=True)
        return edge

    async def ground_community_to_concept(
        self,
        community_id: str,
        concept_id: str,
        *,
        weight: float = 1.0,
        coverage_share: float = 0.0,
        relation_type: str = "covers",
        space: Optional[str] = None,
    ) -> Edge:
        """Attach a community report vertex to a Concept via ``community_concepts``."""
        rel = (relation_type or "").strip().lower()
        if rel not in COMMUNITY_CONCEPT_RELATIONS:
            raise ValueError(
                f"Invalid community grounding relation {relation_type!r}. "
                f"Expected one of {COMMUNITY_CONCEPT_RELATIONS}."
            )
        c_space = self.resolve_concept_space(space)
        return await self._upsert_concept_edge(
            "community_concepts",
            from_id=str(community_id),
            to_id=str(concept_id),
            relation_type=rel,
            payload={
                "weight": float(weight),
                "coverage_share": float(coverage_share),
            },
            space=c_space,
            check_cycle=False,
        )

    async def clear_community_concepts(self, space: Optional[str] = None) -> int:
        """Delete all ``community_concepts`` bridge edges in the resolved concept space."""
        c_space = self.resolve_concept_space(space)
        edges = await self.client.get_edges(
            "community_concepts",
            realm=self.realm,
            space=c_space,
            include_embedding=False,
        )
        for edge in edges:
            await self.client.delete_edge("community_concepts", realm=self.realm, edge_id=edge.id)
        return len(edges)

    async def recompute_concept_depths(self, space: Optional[str] = None) -> Dict[str, int]:
        """Compute topological DAG depths (0 for root concepts) and persist to ``depth``."""
        c_space = self.resolve_concept_space(space)
        concepts = await self.list_concepts(space=space, include_dormant=True)
        hier_edges = await self.client.get_edges(
            "concept_hierarchy", realm=self.realm, space=c_space, include_embedding=False
        )
        parents_of: Dict[str, List[str]] = {str(v.id): [] for v in concepts}
        for e in hier_edges:
            cid, pid = str(e.from_id), str(e.to_id)
            if cid in parents_of and pid in parents_of:
                parents_of[cid].append(pid)

        memo: Dict[str, int] = {}

        def _depth(cid: str, visiting: Set[str]) -> int:
            if cid in memo:
                return memo[cid]
            if cid in visiting:
                return 0
            visiting.add(cid)
            ps = parents_of.get(cid) or []
            d = 0 if not ps else 1 + max(_depth(p, visiting) for p in ps)
            visiting.discard(cid)
            memo[cid] = d
            return d

        for v in concepts:
            cid = str(v.id)
            d = _depth(cid, set())
            payload = dict(v.payload or {})
            if int(payload.get("depth") or 0) != d:
                payload["depth"] = d
                await self.client.update_vertex(
                    "concepts",
                    realm=self.realm,
                    vertex_id=v.id,
                    payload=payload,
                    replace=True,
                )
        return memo

    async def get_concept_hierarchy_edges(self, space: Optional[str] = None) -> List[Edge]:
        c_space = self.resolve_concept_space(space)
        return await self.client.get_edges(
            "concept_hierarchy", realm=self.realm, space=c_space, include_embedding=False
        )

    async def get_concept_association_edges(self, space: Optional[str] = None) -> List[Edge]:
        c_space = self.resolve_concept_space(space)
        return await self.client.get_edges(
            "concept_associations", realm=self.realm, space=c_space, include_embedding=False
        )

    async def get_concept_descendants(
        self,
        concept_ids: Sequence[str],
        *,
        max_depth: int = 3,
        space: Optional[str] = None,
    ) -> Dict[str, List[str]]:
        """Walk downward from each concept along ``concept_hierarchy`` (child -> parent reversed)."""
        if not concept_ids or max_depth <= 0:
            return {str(cid): [] for cid in concept_ids}
        hier_edges = await self.get_concept_hierarchy_edges(space=space)
        children_of: Dict[str, List[str]] = {}
        for e in hier_edges:
            children_of.setdefault(str(e.to_id), []).append(str(e.from_id))

        result: Dict[str, List[str]] = {}
        for root in concept_ids:
            root_s = str(root)
            visited: Set[str] = {root_s}
            frontier = [root_s]
            descendants: List[str] = []
            for _ in range(max_depth):
                nxt: List[str] = []
                for cur in frontier:
                    for ch in children_of.get(cur, []):
                        if ch not in visited:
                            visited.add(ch)
                            descendants.append(ch)
                            nxt.append(ch)
                if not nxt:
                    break
                frontier = nxt
            result[root_s] = descendants
        return result

    async def get_concept_ancestors(
        self,
        concept_ids: Sequence[str],
        *,
        max_depth: int = 3,
        space: Optional[str] = None,
    ) -> Dict[str, List[str]]:
        """Walk upward from each concept along ``concept_hierarchy`` (child -> parent)."""
        if not concept_ids or max_depth <= 0:
            return {str(cid): [] for cid in concept_ids}
        hier_edges = await self.get_concept_hierarchy_edges(space=space)
        parents_of: Dict[str, List[str]] = {}
        for e in hier_edges:
            parents_of.setdefault(str(e.from_id), []).append(str(e.to_id))

        result: Dict[str, List[str]] = {}
        for start in concept_ids:
            start_s = str(start)
            visited: Set[str] = {start_s}
            frontier = [start_s]
            ancestors: List[str] = []
            for _ in range(max_depth):
                nxt: List[str] = []
                for cur in frontier:
                    for par in parents_of.get(cur, []):
                        if par not in visited:
                            visited.add(par)
                            ancestors.append(par)
                            nxt.append(par)
                if not nxt:
                    break
                frontier = nxt
            result[start_s] = ancestors
        return result

    async def get_concepts_for_entities(
        self,
        entity_ids: Sequence[str],
        space: Optional[str] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Return grounded concepts (with stance and confidence) for each entity ID."""
        wanted = {str(eid) for eid in entity_ids}
        out: Dict[str, List[Dict[str, Any]]] = {eid: [] for eid in wanted}
        if not wanted:
            return out
        c_space = self.resolve_concept_space(space)
        edges = await self.client.get_edges(
            "entity_concepts", realm=self.realm, space=c_space, include_embedding=False
        )
        for e in edges:
            fid = str(e.from_id)
            if fid in wanted:
                p = e.payload or {}
                out[fid].append({
                    "concept_id": str(e.to_id),
                    "relation_type": e.relation_type,
                    "confidence": float(p.get("confidence", 1.0)),
                    "rationale": str(p.get("rationale") or ""),
                })
        return out

    async def get_concept_grounding(
        self,
        concept_id: str,
        space: Optional[str] = None,
        *,
        include_dormant: bool = False,
        include_superseded: bool = True,
    ) -> Dict[str, Any]:
        """Return grounded entities, relations (with endpoints), communities, and transitive doc IDs."""
        cid = str(concept_id)
        c_space = self.resolve_concept_space(space)
        ent_edges = [
            e
            for e in await self.client.get_edges(
                "entity_concepts", realm=self.realm, space=c_space, include_embedding=False
            )
            if str(e.to_id) == cid
        ]
        rel_edges = [
            e
            for e in await self.client.get_edges(
                "relation_concepts", realm=self.realm, space=c_space, include_embedding=False
            )
            if str(e.to_id) == cid
        ]
        comm_edges = [
            e
            for e in await self.client.get_edges(
                "community_concepts", realm=self.realm, space=c_space, include_embedding=False
            )
            if str(e.to_id) == cid
        ]

        entities: List[Dict[str, Any]] = []
        ent_ids = [str(e.from_id) for e in ent_edges]
        ent_map: Dict[str, Vertex] = {}
        if ent_ids:
            for v in await self.client.get_vertices_by_ids(
                "entities", realm=self.realm, vertex_ids=ent_ids, include_embedding=False
            ):
                ent_map[str(v.id)] = v
        for e in ent_edges:
            v = ent_map.get(str(e.from_id))
            if v is None:
                continue
            vp = v.payload or {}
            if not include_dormant and vp.get("dormant_since") is not None:
                continue
            ep = e.payload or {}
            entities.append({
                "id": str(v.id),
                "name": vp.get("name"),
                "type": vp.get("type"),
                "description": vp.get("description", ""),
                "dormant_since": vp.get("dormant_since"),
                "grounding_type": e.relation_type,
                "confidence": float(ep.get("confidence", 1.0)),
                "rationale": str(ep.get("rationale") or ""),
            })

        relations: List[Dict[str, Any]] = []
        doc_ids: Set[str] = set()
        rel_ids = [str(e.from_id) for e in rel_edges]
        if rel_ids:
            rel_triples = await self.get_relations_by_ids(
                rel_ids, include_dormant=include_dormant
            )
            rel_by_id = {str(re.id): (re, src, tgt) for re, src, tgt in rel_triples}
            for ge in rel_edges:
                tup = rel_by_id.get(str(ge.from_id))
                if tup is None:
                    continue
                re_obj, src, tgt = tup
                rp = re_obj.payload or {}
                if not include_superseded and rp.get("superseded_by"):
                    continue
                for s_doc in rp.get("sources") or []:
                    if s_doc is not None:
                        doc_ids.add(str(s_doc))
                gp = ge.payload or {}
                relations.append({
                    "id": str(re_obj.id),
                    "edge": re_obj,
                    "from_vertex": src,
                    "to_vertex": tgt,
                    "from_id": str(src.id),
                    "from_name": (src.payload or {}).get("name", str(src.id)),
                    "to_id": str(tgt.id),
                    "to_name": (tgt.payload or {}).get("name", str(tgt.id)),
                    "predicate": re_obj.relation_type,
                    "description": rp.get("description", ""),
                    "negated": bool(rp.get("negated", False)),
                    "superseded_by": rp.get("superseded_by"),
                    "dormant_since": rp.get("dormant_since"),
                    "valid_from": rp.get("valid_from"),
                    "valid_to": rp.get("valid_to"),
                    "t_created": rp.get("t_created"),
                    "t_expired": rp.get("t_expired"),
                    "stance": ge.relation_type,
                    "confidence": float(gp.get("confidence", 1.0)),
                    "rationale": str(gp.get("rationale") or ""),
                })

        # Transitive document provenance via doc_mentions for grounded entities.
        if ent_ids:
            mention_edges = await self.client.get_edges(
                "doc_mentions",
                realm=self.realm,
                space=self.resolve_concept_data_space(space),
                include_embedding=False,
            )
            active_ent_ids = {item["id"] for item in entities}
            for me in mention_edges:
                if str(me.to_id) in active_ent_ids:
                    doc_ids.add(str(me.from_id))

        communities: List[Dict[str, Any]] = []
        comm_ids = [str(e.from_id) for e in comm_edges]
        if comm_ids:
            comm_map = {
                str(v.id): v
                for v in await self.client.get_vertices_by_ids(
                    "communities", realm=self.realm, vertex_ids=comm_ids, include_embedding=False
                )
            }
            for ce in comm_edges:
                cv = comm_map.get(str(ce.from_id))
                if cv is None:
                    continue
                cp = cv.payload or {}
                cep = ce.payload or {}
                communities.append({
                    "community_id": str(cv.id),
                    "title": cp.get("title"),
                    "summary": cp.get("summary"),
                    "level": int(cp.get("level") or 0),
                    "rating": float(cp.get("rating") or 0.0),
                    "weight": float(cep.get("weight", 1.0)),
                    "coverage_share": float(cep.get("coverage_share", 0.0)),
                })

        return {
            "entities": entities,
            "relations": relations,
            "communities": communities,
            "document_ids": sorted(doc_ids),
        }

    async def get_ungrounded_entities_and_relations(
        self,
        space: Optional[str] = None,
        *,
        force: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Return active entities and relations (with embeddings) not yet grounded to concepts."""
        c_space = self.resolve_concept_space(space)
        d_space = self.resolve_concept_data_space(space)

        grounded_entity_ids: Set[str] = set()
        grounded_relation_ids: Set[str] = set()
        if not force:
            for e in await self.client.get_edges(
                "entity_concepts", realm=self.realm, space=c_space, include_embedding=False
            ):
                grounded_entity_ids.add(str(e.from_id))
            for e in await self.client.get_edges(
                "relation_concepts", realm=self.realm, space=c_space, include_embedding=False
            ):
                grounded_relation_ids.add(str(e.from_id))

        ent_vertices = await self.client.get_vertices(
            "entities", realm=self.realm, space=d_space, include_embedding=True
        )
        ent_name_by_id: Dict[str, str] = {}
        ungrounded_entities: List[Dict[str, Any]] = []
        for v in ent_vertices:
            vp = v.payload or {}
            vid = str(v.id)
            ent_name_by_id[vid] = str(vp.get("name") or vid)
            if vp.get("dormant_since") is not None or vp.get("archived_at") is not None:
                continue
            if vid in grounded_entity_ids:
                continue
            ungrounded_entities.append({
                "id": vid,
                "kind": "entity",
                "name": str(vp.get("name") or ""),
                "type": str(vp.get("type") or "Concept"),
                "description": str(vp.get("description") or ""),
                "embedding": list(v.embedding) if v.embedding is not None else None,
            })

        rel_edges = await self.client.get_edges(
            "relations", realm=self.realm, space=d_space, include_embedding=True
        )
        ungrounded_relations: List[Dict[str, Any]] = []
        for r in rel_edges:
            rp = r.payload or {}
            rid = str(r.id)
            if rp.get("dormant_since") is not None:
                continue
            if rid in grounded_relation_ids:
                continue
            src_name = ent_name_by_id.get(str(r.from_id), str(r.from_id))
            tgt_name = ent_name_by_id.get(str(r.to_id), str(r.to_id))
            ungrounded_relations.append({
                "id": rid,
                "kind": "relation",
                "from_id": str(r.from_id),
                "to_id": str(r.to_id),
                "src_name": src_name,
                "tgt_name": tgt_name,
                "predicate": r.relation_type,
                "description": str(rp.get("description") or ""),
                "negated": bool(rp.get("negated", False)),
                "superseded_by": rp.get("superseded_by"),
                "valid_from": rp.get("valid_from"),
                "valid_to": rp.get("valid_to"),
                "embedding": list(r.embedding) if r.embedding is not None else None,
            })

        return ungrounded_entities, ungrounded_relations

    async def refresh_concept_telemetry_and_dormancy(
        self,
        concept_ids: Optional[Sequence[str]] = None,
        space: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Recompute deterministic telemetry and apply dormancy rules across concepts."""
        if concept_ids is not None:
            concepts = []
            for cid in concept_ids:
                v = await self.get_concept_by_id(str(cid), include_dormant=True)
                if v is not None:
                    concepts.append(v)
        else:
            concepts = await self.list_concepts(space=space, include_dormant=True)

        updated_count = 0
        dormant_count = 0
        revived_count = 0

        for v in concepts:
            p = dict(v.payload or {})
            grounding = await self.get_concept_grounding(
                str(v.id),
                space=space,
                include_dormant=False,
                include_superseded=True,
            )
            ents = grounding["entities"]
            rels = grounding["relations"]
            comms = grounding["communities"]
            docs = grounding["document_ids"]

            active_rels = [r for r in rels if not r.get("superseded_by")]
            superseded_rels = [r for r in rels if r.get("superseded_by")]
            negated_rels = [r for r in active_rels if r.get("negated")]

            valid_dates: List[Tuple[Tuple[int, int, int], str]] = []
            for r in rels:
                for k in ("valid_from", "valid_to"):
                    val = r.get(k)
                    if val:
                        valid_dates.append((date_sort_key(str(val)), str(val)))
            valid_dates.sort(key=lambda item: item[0])
            earliest_valid = valid_dates[0][1] if valid_dates else None
            latest_valid = valid_dates[-1][1] if valid_dates else None

            evidence_total = len(ents) + len(active_rels)
            # Bounded salience in [0.0, 1.0]: combines evidence volume and document diversity.
            salience = round(
                min(1.0, (evidence_total / (evidence_total + 5.0)) * 0.7 + (len(docs) / (len(docs) + 3.0)) * 0.3),
                4,
            ) if (evidence_total or docs) else 0.0

            tel = ConceptTelemetry(
                entity_count=len(ents),
                active_relation_count=len(active_rels),
                negated_relation_count=len(negated_rels),
                superseded_relation_count=len(superseded_rels),
                community_count=len(comms),
                document_count=len(docs),
                earliest_valid=earliest_valid,
                latest_valid=latest_valid,
                salience=salience,
            )
            p["telemetry"] = tel.model_dump()

            is_seeded = str(p.get("origin") or "induced") == "seeded"
            was_dormant = p.get("dormant_since") is not None
            if not is_seeded and evidence_total == 0:
                if not was_dormant:
                    p["dormant_since"] = _utc_now()
                    dormant_count += 1
            else:
                if was_dormant:
                    p["dormant_since"] = None
                    revived_count += 1

            await self.client.update_vertex(
                "concepts",
                realm=self.realm,
                vertex_id=v.id,
                payload=p,
                replace=True,
            )
            updated_count += 1

        return {
            "updated": updated_count,
            "dormant": dormant_count,
            "revived": revived_count,
        }

    async def mark_concepts_dirty_for_items(
        self,
        *,
        entity_ids: Sequence[str] = (),
        relation_ids: Sequence[str] = (),
        space: Optional[str] = None,
        refresh_dormancy: bool = False,
    ) -> int:
        """Mark concepts linked to *entity_ids* or *relation_ids* dirty (and optionally refresh dormancy)."""
        c_space = self.resolve_concept_space(space)
        affected: Set[str] = set()
        if entity_ids:
            e_wanted = {str(x) for x in entity_ids}
            for edge in await self.client.get_edges(
                "entity_concepts", realm=self.realm, space=c_space, include_embedding=False
            ):
                if str(edge.from_id) in e_wanted:
                    affected.add(str(edge.to_id))
        if relation_ids:
            r_wanted = {str(x) for x in relation_ids}
            for edge in await self.client.get_edges(
                "relation_concepts", realm=self.realm, space=c_space, include_embedding=False
            ):
                if str(edge.from_id) in r_wanted:
                    affected.add(str(edge.to_id))

        for cid in affected:
            await self._mark_concept_dirty(cid, revive=False)

        if refresh_dormancy and affected:
            await self.refresh_concept_telemetry_and_dormancy(
                concept_ids=sorted(affected), space=space
            )
        return len(affected)

    async def update_concept_dossier(
        self,
        concept_id: str,
        dossier: ConceptDossier,
        embedding: List[float],
    ) -> Optional[Vertex]:
        """Persist a synthesized ConceptDossier, refresh embedding, and clear ``dirty``."""
        v = await self.get_concept_by_id(concept_id, include_dormant=True)
        if v is None:
            return None
        payload = dict(v.payload or {})
        payload["dossier"] = dossier.model_dump()
        payload["synthesized_at"] = _utc_now()
        payload["dirty"] = False
        return await self.client.update_vertex(
            "concepts",
            realm=self.realm,
            vertex_id=v.id,
            payload=payload,
            embedding=embedding,
            replace=True,
        )

    async def refresh_community_concept_bridges(self, space: Optional[str] = None) -> int:
        """Derive ``community_concepts`` bridge edges from member entities' concept groundings."""
        c_space = self.resolve_concept_space(space)
        d_space = self.resolve_concept_data_space(space)

        await self.clear_community_concepts(space=space)

        concepts = await self.list_concepts(space=space, include_dormant=False)
        if not concepts:
            return 0
        active_concept_ids = {str(v.id) for v in concepts}

        communities = await self.client.get_vertices(
            "communities", realm=self.realm, space=d_space, include_embedding=False
        )
        if not communities:
            return 0

        member_edges = await self.client.get_edges(
            "community_members", realm=self.realm, space=d_space, include_embedding=False
        )
        ent_concept_edges = await self.client.get_edges(
            "entity_concepts", realm=self.realm, space=c_space, include_embedding=False
        )

        # Map entity -> [(concept_id, confidence)]
        concepts_by_entity: Dict[str, List[Tuple[str, float]]] = {}
        for ec in ent_concept_edges:
            cid = str(ec.to_id)
            if cid not in active_concept_ids:
                continue
            conf = float((ec.payload or {}).get("confidence", 1.0))
            concepts_by_entity.setdefault(str(ec.from_id), []).append((cid, conf))

        # Map community -> member entity IDs
        members_by_comm: Dict[str, Set[str]] = {}
        for me in member_edges:
            members_by_comm.setdefault(str(me.from_id), set()).add(str(me.to_id))

        # Roll up L0 communities from member entity groundings; L1+ communities from children.
        child_edges = await self.client.get_edges(
            "community_children", realm=self.realm, space=d_space, include_embedding=False
        )
        children_by_parent: Dict[str, List[str]] = {}
        for ce in child_edges:
            children_by_parent.setdefault(str(ce.from_id), []).append(str(ce.to_id))

        comm_concept_weights: Dict[str, Dict[str, Tuple[float, int]]] = {}
        for comm in sorted(communities, key=lambda cv: int((cv.payload or {}).get("level") or 0)):
            comm_id = str(comm.id)
            members = members_by_comm.get(comm_id, set())
            if members:
                scores: Dict[str, Tuple[float, int]] = {}
                for eid in members:
                    for cid, conf in concepts_by_entity.get(eid, []):
                        w_sum, cnt = scores.get(cid, (0.0, 0))
                        scores[cid] = (w_sum + conf, cnt + 1)
                if scores:
                    comm_concept_weights[comm_id] = scores
            else:
                # L1+ parent community: roll up child communities' concept weights.
                scores = {}
                for child_id in children_by_parent.get(comm_id, []):
                    for cid, (w_sum, cnt) in comm_concept_weights.get(child_id, {}).items():
                        pw, pc = scores.get(cid, (0.0, 0))
                        scores[cid] = (pw + w_sum, pc + cnt)
                if scores:
                    comm_concept_weights[comm_id] = scores

        created = 0
        for comm in communities:
            comm_id = str(comm.id)
            scores = comm_concept_weights.get(comm_id)
            if not scores:
                continue
            denom = max(1, len(members_by_comm.get(comm_id, set())) or sum(c for _, c in scores.values()))
            for cid, (w_sum, cnt) in scores.items():
                await self.ground_community_to_concept(
                    comm_id,
                    cid,
                    weight=round(w_sum, 4),
                    coverage_share=round(min(1.0, cnt / float(denom)), 4),
                    space=space,
                )
                created += 1
        return created

    # ------------------------------------------------- ontology specs & merges

    async def get_ontology_spec(self, space: Optional[str] = None) -> OntologySpec:
        """Load the persisted OntologySpec for the resolved concept space (empty if none)."""
        c_space = self.resolve_concept_space(space)
        rows = await self.client.find_vertices(
            "ontology_specs",
            realm=self.realm,
            space=c_space,
            filters={"key": "active_ontology"},
            include_embedding=False,
        )
        if not rows:
            return OntologySpec()
        raw = dict(rows[0].payload or {})
        raw.pop("key", None)
        return OntologySpec.model_validate(raw)

    async def save_ontology_spec(
        self,
        spec: OntologySpec,
        space: Optional[str] = None,
    ) -> OntologySpec:
        """Persist a new version of *spec* in ``ontology_specs`` via post-graph."""
        c_space = self.resolve_concept_space(space)
        rows = await self.client.find_vertices(
            "ontology_specs",
            realm=self.realm,
            space=c_space,
            filters={"key": "active_ontology"},
            include_embedding=False,
        )
        prev_ver = int((rows[0].payload or {}).get("version") or 0) if rows else 0
        next_spec = spec.model_copy(
            update={
                "version": max(prev_ver + 1, int(spec.version or 0)),
                "updated_at": _utc_now(),
            }
        )
        payload = {"key": "active_ontology", **next_spec.model_dump()}
        if rows:
            await self.client.update_vertex(
                "ontology_specs",
                realm=self.realm,
                vertex_id=rows[0].id,
                payload=payload,
                replace=True,
            )
        else:
            await self.client.add_vertex(
                "ontology_specs",
                realm=self.realm,
                space=c_space,
                payload=payload,
            )
        return next_spec

    async def add_concept_slot(
        self,
        concept_id: str,
        slot: ConceptSlot,
    ) -> Optional[Vertex]:
        """Attach or merge an expected :class:`ConceptSlot` onto a Concept vertex."""
        v = await self.get_concept_by_id(concept_id, include_dormant=True)
        if v is None:
            return None
        payload = dict(v.payload or {})
        payload["slots"] = self._merge_slots(payload.get("slots") or [], [slot])
        return await self.client.update_vertex(
            "concepts",
            realm=self.realm,
            vertex_id=v.id,
            payload=payload,
            replace=True,
        )

    async def merge_concepts(
        self,
        source_id: str,
        target_id: str,
        *,
        space: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Merge *source_id* into *target_id*, re-pointing all edges and preserving aliases and slots.

        Refuses to delete a ``locked=True`` concept.
        """
        sid, tid = str(source_id), str(target_id)
        if sid == tid:
            raise ValueError("Cannot merge a concept into itself.")
        src_v = await self.get_concept_by_id(sid, include_dormant=True)
        tgt_v = await self.get_concept_by_id(tid, include_dormant=True)
        if src_v is None or tgt_v is None:
            raise ValueError(f"Cannot merge missing concept(s): source={sid!r}, target={tid!r}")
        src_c = self.vertex_to_concept(src_v)
        tgt_c = self.vertex_to_concept(tgt_v)
        if src_c.locked:
            raise ValueError(
                f"Cannot merge locked concept {src_c.name!r} into {tgt_c.name!r}; "
                f"reverse the merge direction or unlock it first."
            )

        c_space = self.resolve_concept_space(space)

        # Merge aliases, slots, and fallback metadata into target.
        tgt_payload = dict(tgt_v.payload or {})
        tgt_payload["aliases"] = self._merge_aliases(
            tgt_payload.get("aliases") or [],
            [src_c.name] + list(src_c.aliases),
            tgt_c.name,
        )
        if src_c.slots:
            tgt_payload["slots"] = self._merge_slots(
                tgt_payload.get("slots") or [], src_c.slots
            )
        if not tgt_c.locked:
            if not tgt_payload.get("definition") and src_c.definition:
                tgt_payload["definition"] = src_c.definition
            if not tgt_payload.get("scope_in") and src_c.scope_in:
                tgt_payload["scope_in"] = src_c.scope_in
            if not tgt_payload.get("scope_out") and src_c.scope_out:
                tgt_payload["scope_out"] = src_c.scope_out
        tgt_payload["dirty"] = True
        if tgt_payload.get("origin") != "seeded":
            tgt_payload["origin"] = "merged"
        await self.client.update_vertex(
            "concepts", realm=self.realm, vertex_id=tgt_v.id, payload=tgt_payload, replace=True
        )

        repointed = 0
        # Re-point entity_concepts and relation_concepts edges.
        for tbl in ("entity_concepts", "relation_concepts"):
            for e in await self.client.get_edges(
                tbl, realm=self.realm, space=c_space, include_embedding=False
            ):
                if str(e.to_id) == sid:
                    await self._upsert_concept_edge(
                        tbl,
                        from_id=str(e.from_id),
                        to_id=tid,
                        relation_type=e.relation_type,
                        payload=dict(e.payload or {}),
                        space=c_space,
                        check_cycle=False,
                    )
                    repointed += 1

        # Re-point concept_hierarchy (skipping self-loops and cyclic edges).
        for e in await self.client.get_edges(
            "concept_hierarchy", realm=self.realm, space=c_space, include_embedding=False
        ):
            new_from = tid if str(e.from_id) == sid else str(e.from_id)
            new_to = tid if str(e.to_id) == sid else str(e.to_id)
            if (new_from == str(e.from_id) and new_to == str(e.to_id)) or new_from == new_to:
                continue
            try:
                await self._upsert_concept_edge(
                    "concept_hierarchy",
                    from_id=new_from,
                    to_id=new_to,
                    relation_type=e.relation_type,
                    payload=dict(e.payload or {}),
                    space=c_space,
                    check_cycle=True,
                )
                repointed += 1
            except CyclicReferenceError:
                pass

        # Re-point concept_associations (skipping self-loops).
        for e in await self.client.get_edges(
            "concept_associations", realm=self.realm, space=c_space, include_embedding=False
        ):
            new_from = tid if str(e.from_id) == sid else str(e.from_id)
            new_to = tid if str(e.to_id) == sid else str(e.to_id)
            if (new_from == str(e.from_id) and new_to == str(e.to_id)) or new_from == new_to:
                continue
            await self._upsert_concept_edge(
                "concept_associations",
                from_id=new_from,
                to_id=new_to,
                relation_type=e.relation_type,
                payload=dict(e.payload or {}),
                space=c_space,
                check_cycle=False,
            )
            repointed += 1

        # Delete source concept (post-graph FK cascades remaining edges pointing to source).
        await self.client.delete_vertex("concepts", realm=self.realm, vertex_id=src_v.id)
        await self.recompute_concept_depths(space=space)
        await self.refresh_community_concept_bridges(space=space)
        await self.refresh_concept_telemetry_and_dormancy(concept_ids=[tid], space=space)

        return {
            "merged_from": src_c.name,
            "merged_into": tgt_c.name,
            "target_id": tid,
            "edges_repointed": repointed,
        }

    async def get_ontology_graph_view(self, space: Optional[str] = None) -> Dict[str, Any]:
        """Load active entities, active relations, concepts, and concept groundings for discovery/audit."""
        c_space = self.resolve_concept_space(space)
        d_space = self.resolve_concept_data_space(space)

        ent_vertices = await self.client.get_vertices(
            "entities", realm=self.realm, space=d_space, include_embedding=True
        )
        entities_by_id: Dict[str, Dict[str, Any]] = {}
        for v in ent_vertices:
            vp = v.payload or {}
            if vp.get("dormant_since") is not None or vp.get("archived_at") is not None:
                continue
            entities_by_id[str(v.id)] = {
                "id": str(v.id),
                "name": str(vp.get("name") or str(v.id)),
                "type": str(vp.get("type") or "Concept"),
                "description": str(vp.get("description") or ""),
                "embedding": list(v.embedding) if v.embedding is not None else None,
            }

        rel_edges = await self.client.get_edges(
            "relations", realm=self.realm, space=d_space, include_embedding=True
        )
        active_relations: List[Dict[str, Any]] = []
        all_non_dormant_relations: List[Dict[str, Any]] = []
        for r in rel_edges:
            rp = r.payload or {}
            if rp.get("dormant_since") is not None:
                continue
            src = entities_by_id.get(str(r.from_id))
            tgt = entities_by_id.get(str(r.to_id))
            row = {
                "id": str(r.id),
                "from_id": str(r.from_id),
                "to_id": str(r.to_id),
                "from_name": src["name"] if src else str(r.from_id),
                "to_name": tgt["name"] if tgt else str(r.to_id),
                "predicate": r.relation_type,
                "description": str(rp.get("description") or ""),
                "negated": bool(rp.get("negated", False)),
                "superseded_by": rp.get("superseded_by"),
                "valid_from": rp.get("valid_from"),
                "valid_to": rp.get("valid_to"),
                "t_created": rp.get("t_created"),
                "embedding": list(r.embedding) if r.embedding is not None else None,
            }
            all_non_dormant_relations.append(row)
            if not rp.get("superseded_by"):
                active_relations.append(row)

        concept_vertices = await self.list_concepts(
            space=space, include_dormant=False, include_embedding=True
        )
        concepts_by_id: Dict[str, Concept] = {}
        concept_embeddings: Dict[str, List[float]] = {}
        for cv in concept_vertices:
            cid = str(cv.id)
            concepts_by_id[cid] = self.vertex_to_concept(cv)
            if cv.embedding is not None:
                concept_embeddings[cid] = list(cv.embedding)

        entity_to_concepts: Dict[str, Set[str]] = {}
        concept_to_entities: Dict[str, Set[str]] = {cid: set() for cid in concepts_by_id}
        for ec in await self.client.get_edges(
            "entity_concepts", realm=self.realm, space=c_space, include_embedding=False
        ):
            eid, cid = str(ec.from_id), str(ec.to_id)
            if eid in entities_by_id and cid in concepts_by_id:
                entity_to_concepts.setdefault(eid, set()).add(cid)
                concept_to_entities[cid].add(eid)

        concept_to_relations: Dict[str, Set[str]] = {cid: set() for cid in concepts_by_id}
        active_rel_ids = {r["id"] for r in active_relations}
        for rc in await self.client.get_edges(
            "relation_concepts", realm=self.realm, space=c_space, include_embedding=False
        ):
            rid, cid = str(rc.from_id), str(rc.to_id)
            if rid in active_rel_ids and cid in concepts_by_id:
                concept_to_relations[cid].add(rid)

        hier_edges = await self.get_concept_hierarchy_edges(space=space)
        assoc_edges = await self.get_concept_association_edges(space=space)

        return {
            "entities_by_id": entities_by_id,
            "active_relations": active_relations,
            "all_relations": all_non_dormant_relations,
            "concepts_by_id": concepts_by_id,
            "concept_embeddings": concept_embeddings,
            "entity_to_concepts": entity_to_concepts,
            "concept_to_entities": concept_to_entities,
            "concept_to_relations": concept_to_relations,
            "hierarchy_edges": hier_edges,
            "association_edges": assoc_edges,
        }

    # ------------------------------------------------------------ Signals layer

    def _validated_signal_scope(self) -> str:
        scope = (self.config.signal_scope or "space").strip().lower() or "space"
        if scope not in VALID_SIGNAL_SCOPES:
            raise ValueError(
                f"Invalid signal_scope {self.config.signal_scope!r}; expected 'space' or 'realm'."
            )
        return scope

    def register_default_signal_specs(self) -> Dict[str, SignalSpec]:
        """Register built-in RAG signal specs (trust, salience, relevance) if not already registered."""
        scope = self._validated_signal_scope()
        defaults = build_default_rag_signal_specs(scope=scope)
        for name, spec in defaults.items():
            if self.client.get_registered_signal_spec(name) is None:
                self.client.register_signal_spec(spec)
        return defaults

    def register_signal_spec(self, spec: SignalSpec) -> SignalSpec:
        """Register or override a ``SignalSpec`` on the underlying client."""
        return self.client.register_signal_spec(spec)

    def unregister_signal_spec(self, name: str) -> bool:
        """Remove a registered ``SignalSpec`` from the underlying client."""
        return self.client.unregister_signal_spec(name)

    def list_registered_signal_specs(self) -> List[SignalSpec]:
        """Return all in-memory registered ``SignalSpec`` definitions."""
        return self.client.list_registered_signal_specs()

    async def save_signal_spec(self, spec: SignalSpec) -> SignalSpec:
        """Persist a declarative ``SignalSpec`` in PostgreSQL for this realm."""
        return await self.client.save_signal_spec(spec, realm=self.realm)

    async def get_signal_spec(self, name: str) -> Optional[SignalSpec]:
        """Load a persisted ``SignalSpec`` from PostgreSQL for this realm."""
        return await self.client.get_signal_spec(name, realm=self.realm)

    async def list_signal_specs(self) -> List[SignalSpec]:
        """List all persisted ``SignalSpec`` rows in PostgreSQL for this realm."""
        return await self.client.list_signal_specs(realm=self.realm)

    async def delete_signal_spec(self, name: str) -> bool:
        """Delete a persisted ``SignalSpec`` from PostgreSQL for this realm."""
        return await self.client.delete_signal_spec(name, realm=self.realm)

    async def _resolve_entity_vertex_id(
        self, entity_id_or_name: Union[str, int], space: Optional[str] = None
    ) -> str:
        raw = str(entity_id_or_name).strip()
        if not raw:
            raise ValueError("entity_id_or_name must be non-empty.")
        if raw.isdigit():
            return raw
        if "/" in raw and raw.split("/")[-1].isdigit():
            return raw.split("/")[-1]
        v = await self.find_entity(raw, space=space or self.space)
        if v is None:
            raise ValueError(
                f"Entity {entity_id_or_name!r} not found in realm {self.realm!r} "
                f"(space={(space or self.space)!r})."
            )
        return str(v.id)

    async def _resolve_concept_vertex_id(
        self, concept_id_or_name: Union[str, int], space: Optional[str] = None
    ) -> str:
        raw = str(concept_id_or_name).strip()
        if not raw:
            raise ValueError("concept_id_or_name must be non-empty.")
        if raw.isdigit():
            return raw
        v = await self.resolve_concept(raw, space=space)
        if v is None:
            raise ValueError(
                f"Concept {concept_id_or_name!r} not found in realm {self.realm!r}."
            )
        return str(v.id)

    def _effective_rag_policy(
        self,
        *,
        kind: str,
        signal_name: str,
        spec: Optional[SignalSpec],
        policy: Optional[RipplePolicy],
        now: Optional[datetime],
    ) -> Optional[RipplePolicy]:
        """Return explicit policy, spec policy, or a RAG-aware default policy."""
        if policy is not None:
            return policy
        if spec is not None:
            return None
        if self.client.get_registered_signal_spec(signal_name) is not None and kind == "entity":
            return None
        return build_rag_ripple_policy(
            kind=kind,
            scope=self._validated_signal_scope(),
            now=now,
        )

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
        """Emit an additive signal on an entity and ripple across active RAG relations/concepts."""
        eid = await self._resolve_entity_vertex_id(entity_id_or_name, space=space)
        eff_pol = self._effective_rag_policy(
            kind="entity", signal_name=signal_name, spec=spec, policy=policy, now=now
        )
        return await self.client.emit_vertex_signal(
            "entities",
            self.realm,
            eid,
            signal_name,
            delta,
            spec=spec,
            policy=eff_pol,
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
        eid = await self._resolve_entity_vertex_id(entity_id_or_name, space=space)
        eff_pol = self._effective_rag_policy(
            kind="entity", signal_name=signal_name, spec=spec, policy=policy, now=now
        )
        return await self.client.set_vertex_signal(
            "entities",
            self.realm,
            eid,
            signal_name,
            target,
            target_is_latent=target_is_latent,
            spec=spec,
            policy=eff_pol,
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
        eid = await self._resolve_entity_vertex_id(entity_id_or_name, space=space)
        eff_pol = self._effective_rag_policy(
            kind="entity", signal_name=signal_name, spec=spec, policy=policy, now=now
        )
        return await self.client.clear_vertex_signal(
            "entities",
            self.realm,
            eid,
            signal_name,
            spec=spec,
            policy=eff_pol,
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
        """Emit an additive signal on a concept and ripple across hierarchy, associations, and entities."""
        cid = await self._resolve_concept_vertex_id(concept_id_or_name, space=space)
        eff_pol = self._effective_rag_policy(
            kind="concept", signal_name=signal_name, spec=spec, policy=policy, now=now
        )
        return await self.client.emit_vertex_signal(
            "concepts",
            self.realm,
            cid,
            signal_name,
            delta,
            spec=spec,
            policy=eff_pol,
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
        cid = await self._resolve_concept_vertex_id(concept_id_or_name, space=space)
        eff_pol = self._effective_rag_policy(
            kind="concept", signal_name=signal_name, spec=spec, policy=policy, now=now
        )
        return await self.client.set_vertex_signal(
            "concepts",
            self.realm,
            cid,
            signal_name,
            target,
            target_is_latent=target_is_latent,
            spec=spec,
            policy=eff_pol,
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
        cid = await self._resolve_concept_vertex_id(concept_id_or_name, space=space)
        eff_pol = self._effective_rag_policy(
            kind="concept", signal_name=signal_name, spec=spec, policy=policy, now=now
        )
        return await self.client.clear_vertex_signal(
            "concepts",
            self.realm,
            cid,
            signal_name,
            spec=spec,
            policy=eff_pol,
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
        """Emit an additive signal on a document chunk (defaults to ``propagate=False``).

        When ``propagate=True`` and ``policy`` is omitted, ripples outward across
        ``doc_mentions`` onto mentioned entities within the configured signal scope.
        """
        eff_policy = policy
        if propagate and eff_policy is None:
            eff_policy = build_rag_ripple_policy(
                kind="document",
                scope=self._validated_signal_scope(),
                max_hops=1,
                now=now,
            )
        return await self.client.emit_vertex_signal(
            "documents",
            self.realm,
            str(document_id),
            signal_name,
            delta,
            spec=spec,
            policy=eff_policy,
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
        eff_policy = policy
        if propagate and eff_policy is None:
            eff_policy = build_rag_ripple_policy(
                kind="document",
                scope=self._validated_signal_scope(),
                max_hops=1,
                now=now,
            )
        return await self.client.set_vertex_signal(
            "documents",
            self.realm,
            str(document_id),
            signal_name,
            target,
            target_is_latent=target_is_latent,
            spec=spec,
            policy=eff_policy,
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
        eff_policy = policy
        if propagate and eff_policy is None:
            eff_policy = build_rag_ripple_policy(
                kind="document",
                scope=self._validated_signal_scope(),
                max_hops=1,
                now=now,
            )
        return await self.client.clear_vertex_signal(
            "documents",
            self.realm,
            str(document_id),
            signal_name,
            spec=spec,
            policy=eff_policy,
            half_life_seconds=half_life_seconds,
            squash=squash,
            propagate=propagate,
            space=space,
            now=now,
        )

    async def _resolve_document_chunks_and_active(
        self,
        doc_key_or_source: str,
        *,
        space: Optional[str] = None,
        scope_override: Optional[str] = None,
    ) -> Tuple[List[str], Set[str], Optional[str]]:
        """Resolve matching chunk IDs and all active (non-tombstoned) chunk IDs in scope."""
        key = str(doc_key_or_source).strip()
        eff_scope = scope_override or self._validated_signal_scope()
        eff_space = space if space is not None else (
            None if eff_scope == "realm" else self.space
        )
        if not key:
            return [], set(), eff_space
        chunks = await self.client.get_vertices(
            "documents",
            self.realm,
            space=eff_space,
            include_embedding=False,
            include_signals=False,
        )
        matched: List[str] = []
        active_ids: Set[str] = set()
        for v in chunks:
            payload = v.payload if isinstance(v.payload, dict) else {}
            if payload.get("tombstoned") is True or payload.get("tombstoned_at") is not None:
                continue
            vid = str(v.id)
            active_ids.add(vid)
            if (
                vid == key
                or payload.get("doc_key") == key
                or payload.get("source") == key
                or payload.get("document") == key
            ):
                matched.append(vid)
        return matched, active_ids, eff_space

    async def _resolve_document_chunk_ids(
        self,
        doc_key_or_source: str,
        *,
        space: Optional[str] = None,
    ) -> List[str]:
        """Resolve all chunk vertex IDs belonging to a document by ``doc_key``, ``source``, or ``document``."""
        matched, _, _ = await self._resolve_document_chunks_and_active(
            doc_key_or_source, space=space
        )
        return matched

    async def _find_shared_hub_entity_ids(
        self,
        target_chunk_ids: Sequence[str],
        active_chunk_ids: Set[str],
        *,
        eff_space: Optional[str],
    ) -> Set[str]:
        """Find entity IDs mentioned by both target chunks and at least one other active chunk."""
        target_set = {str(cid) for cid in target_chunk_ids}
        other_active_chunks = active_chunk_ids - target_set
        if not target_set or not other_active_chunks:
            return set()
        mention_edges = await self.client.get_edges(
            "doc_mentions",
            self.realm,
            space=eff_space,
            include_embedding=False,
            include_signals=False,
        )
        mentioned_by_target: Set[str] = set()
        mentioned_by_other: Set[str] = set()
        for edge in mention_edges:
            if not is_edge_active_for_ripple(edge):
                continue
            fid = str(edge.from_id)
            tid = str(edge.to_id)
            if fid in target_set:
                mentioned_by_target.add(tid)
            elif fid in other_active_chunks:
                mentioned_by_other.add(tid)
        return mentioned_by_target & mentioned_by_other

    def _derive_source_ripple_args(
        self,
        *,
        shared_hub_ids: Set[str],
        spec: Optional[SignalSpec],
        policy: Optional[RipplePolicy],
        eff_scope: str,
        now: Optional[datetime],
    ) -> Tuple[Optional[SignalSpec], Optional[RipplePolicy]]:
        """Derive non-mutated ``(spec, policy)`` merging *shared_hub_ids* into exclusions."""
        if not shared_hub_ids:
            return spec, policy
        sorted_hubs = sorted(shared_hub_ids)
        if policy is not None:
            return spec, with_excluded_entity_ids(policy, sorted_hubs, now=now)
        if spec is not None:
            base_pol = spec.policy
            if base_pol.edge_tables is not None and "doc_mentions" not in base_pol.edge_tables:
                derived_pol = build_rag_ripple_policy(
                    kind="document",
                    scope=base_pol.scope or eff_scope,
                    max_hops=1,
                    max_targets=base_pol.max_targets,
                    min_magnitude=base_pol.min_magnitude,
                    hop_decay=base_pol.hop_decay,
                    degree_damping=base_pol.degree_damping,
                    allow_sign_inversion=base_pol.allow_sign_inversion,
                    use_embedding_similarity=base_pol.use_embedding_similarity,
                    edge_signal=base_pol.edge_signal,
                    path_aggregation=base_pol.path_aggregation,
                    direction=base_pol.direction,
                    materialize_edges=base_pol.materialize_edges,
                    exclude_entity_ids=sorted_hubs,
                    now=now,
                )
            else:
                derived_pol = with_excluded_entity_ids(base_pol, sorted_hubs, now=now)
            derived_spec = dataclasses.replace(spec, policy=derived_pol)
            return derived_spec, derived_pol
        derived_pol = build_rag_ripple_policy(
            kind="document",
            scope=eff_scope,
            max_hops=1,
            exclude_entity_ids=sorted_hubs,
            now=now,
        )
        return None, derived_pol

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
        """Emit an additive signal across every chunk matching ``doc_key``, ``source``, or ``document``.

        When ``exclude_shared_hubs=True`` and ``propagate=True``, entities mentioned
        by both the target document chunks and at least one other active
        (non-tombstoned) document chunk in the same scope are merged into the
        ripple policy's ``exclude_entity_ids`` without mutating caller-supplied
        ``spec`` or ``policy``.
        """
        eff_scope = (
            policy.scope
            if policy is not None and policy.scope
            else (
                spec.policy.scope
                if spec is not None and spec.policy.scope
                else self._validated_signal_scope()
            )
        )
        chunk_ids, active_ids, eff_space = await self._resolve_document_chunks_and_active(
            doc_key_or_source, space=space, scope_override=eff_scope
        )
        if not chunk_ids:
            return []

        eff_spec = spec
        eff_policy = policy
        if propagate and exclude_shared_hubs:
            shared_hub_ids = await self._find_shared_hub_entity_ids(
                chunk_ids, active_ids, eff_space=eff_space
            )
            eff_spec, eff_policy = self._derive_source_ripple_args(
                shared_hub_ids=shared_hub_ids,
                spec=spec,
                policy=policy,
                eff_scope=eff_scope,
                now=now,
            )

        receipts: List[RippleReceipt] = []
        for cid in chunk_ids:
            receipts.append(
                await self.emit_document_signal(
                    cid,
                    signal_name,
                    delta,
                    spec=eff_spec,
                    policy=eff_policy,
                    half_life_seconds=half_life_seconds,
                    squash=squash,
                    propagate=propagate,
                    space=space,
                    now=now,
                )
            )
        return receipts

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
        """Retract a direct signal across every chunk matching ``doc_key``, ``source``, or ``document``."""
        eff_scope = (
            policy.scope
            if policy is not None and policy.scope
            else (
                spec.policy.scope
                if spec is not None and spec.policy.scope
                else self._validated_signal_scope()
            )
        )
        chunk_ids, active_ids, eff_space = await self._resolve_document_chunks_and_active(
            doc_key_or_source, space=space, scope_override=eff_scope
        )
        if not chunk_ids:
            return []

        eff_spec = spec
        eff_policy = policy
        if propagate and exclude_shared_hubs:
            shared_hub_ids = await self._find_shared_hub_entity_ids(
                chunk_ids, active_ids, eff_space=eff_space
            )
            eff_spec, eff_policy = self._derive_source_ripple_args(
                shared_hub_ids=shared_hub_ids,
                spec=spec,
                policy=policy,
                eff_scope=eff_scope,
                now=now,
            )

        receipts: List[RippleReceipt] = []
        for cid in chunk_ids:
            receipts.append(
                await self.clear_document_signal(
                    cid,
                    signal_name,
                    spec=eff_spec,
                    policy=eff_policy,
                    half_life_seconds=half_life_seconds,
                    squash=squash,
                    propagate=propagate,
                    space=space,
                    now=now,
                )
            )
        return receipts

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
        eff_pol = self._effective_rag_policy(
            kind="entity", signal_name=signal_name, spec=spec, policy=policy, now=now
        )
        return await self.client.emit_edge_signal(
            "relations",
            self.realm,
            str(edge_id),
            signal_name,
            delta,
            spec=spec,
            policy=eff_pol,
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
        """Set a relation edge's direct signal to *target* and ripple the exact delta."""
        eff_pol = self._effective_rag_policy(
            kind="entity", signal_name=signal_name, spec=spec, policy=policy, now=now
        )
        return await self.client.set_edge_signal(
            "relations",
            self.realm,
            str(edge_id),
            signal_name,
            target,
            target_is_latent=target_is_latent,
            spec=spec,
            policy=eff_pol,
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
        """Retract a relation edge's direct signal to 0 and ripple the exact negative delta."""
        eff_pol = self._effective_rag_policy(
            kind="entity", signal_name=signal_name, spec=spec, policy=policy, now=now
        )
        return await self.client.clear_edge_signal(
            "relations",
            self.realm,
            str(edge_id),
            signal_name,
            spec=spec,
            policy=eff_pol,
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
        """Push an entity's existing direct signals outward through the current graph."""
        eid = await self._resolve_entity_vertex_id(entity_id_or_name, space=space)
        eff_pol = policy or build_rag_ripple_policy(
            kind="entity", scope=self._validated_signal_scope(), now=now
        )
        return await self.client.propagate_vertex_signals(
            "entities",
            self.realm,
            eid,
            signal_names=signal_names,
            policy=eff_pol,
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
        eff_pol = policy or build_rag_ripple_policy(
            kind="entity", scope=self._validated_signal_scope(), now=now
        )
        return await self.client.propagate_across_edge(
            "relations",
            self.realm,
            str(edge_id),
            signal_names=signal_names,
            policy=eff_pol,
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
        """Rank entities by their continuous-time decayed signal value."""
        eff_space = space if space is not None else (
            None if self._validated_signal_scope() == "realm" else self.space
        )
        return await self.client.get_top_vertices_by_signal(
            "entities",
            self.realm,
            signal_name,
            limit=limit,
            min_value=min_value,
            max_value=max_value,
            descending=descending,
            space=eff_space,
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
        """Rank concepts by their continuous-time decayed signal value."""
        eff_space = self.resolve_concept_space(space) if self._validated_signal_scope() == "space" else None
        return await self.client.get_top_vertices_by_signal(
            "concepts",
            self.realm,
            signal_name,
            limit=limit,
            min_value=min_value,
            max_value=max_value,
            descending=descending,
            space=eff_space,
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
        """Rank document chunks by their continuous-time decayed signal value."""
        eff_space = space if space is not None else (
            None if self._validated_signal_scope() == "realm" else self.space
        )
        return await self.client.get_top_vertices_by_signal(
            "documents",
            self.realm,
            signal_name,
            limit=limit,
            min_value=min_value,
            max_value=max_value,
            descending=descending,
            space=eff_space,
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
        """Rank relations by their continuous-time decayed signal value."""
        eff_space = space if space is not None else (
            None if self._validated_signal_scope() == "realm" else self.space
        )
        fid = (
            await self._resolve_entity_vertex_id(from_entity, space=space)
            if from_entity is not None
            else None
        )
        tid = (
            await self._resolve_entity_vertex_id(to_entity, space=space)
            if to_entity is not None
            else None
        )
        return await self.client.get_top_edges_by_signal(
            "relations",
            self.realm,
            signal_name,
            limit=limit,
            min_value=min_value,
            max_value=max_value,
            descending=descending,
            from_id=fid,
            to_id=tid,
            space=eff_space,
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
        eid = await self._resolve_entity_vertex_id(entity_id_or_name, space=space)
        eff_pol = self._effective_rag_policy(
            kind="entity", signal_name=signal_name, spec=spec, policy=policy, now=now
        )
        return await self.client.infer_vertex_signal(
            "entities",
            self.realm,
            eid,
            signal_name,
            spec=spec,
            policy=eff_pol,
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
        """Infer all (or selected) property signals on an entity from its neighborhood."""
        eid = await self._resolve_entity_vertex_id(entity_id_or_name, space=space)
        eff_pol = policy or build_rag_ripple_policy(
            kind="entity", scope=self._validated_signal_scope(), now=now
        )
        return await self.client.infer_vertex_signals(
            "entities",
            self.realm,
            eid,
            signal_names=signal_names,
            policy=eff_pol,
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
        fid = await self._resolve_entity_vertex_id(from_entity, space=space)
        tid = await self._resolve_entity_vertex_id(to_entity, space=space)
        eff_pol = self._effective_rag_policy(
            kind="entity", signal_name=signal_name, spec=spec, policy=policy, now=now
        )
        return await self.client.infer_edge_signal(
            "relations",
            self.realm,
            fid,
            tid,
            signal_name,
            spec=spec,
            policy=eff_pol,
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
        fid = await self._resolve_entity_vertex_id(from_entity, space=space)
        eff_pol = self._effective_rag_policy(
            kind="entity", signal_name=signal_name, spec=spec, policy=policy, now=now
        )
        return await self.client.infer_edge_signals_for_vertex(
            "relations",
            self.realm,
            fid,
            signal_name,
            limit=limit,
            exclude_existing=exclude_existing,
            min_value=min_value,
            spec=spec,
            policy=eff_pol,
            space=space,
            now=now,
        )

    async def get_signals_by_ids(
        self,
        table_name: str,
        ids: Sequence[Union[str, int]],
        *,
        is_edge: bool = False,
    ) -> Dict[str, Dict[str, Any]]:
        """Batch-fetch raw ``signals`` dicts for vertex or edge IDs (returns empty if disabled)."""
        clean_ids = [str(i) for i in ids if i is not None]
        if not clean_ids:
            return {}
        if is_edge:
            rows = await self.client.get_edges_by_ids(
                table_name,
                self.realm,
                clean_ids,
                include_embedding=False,
                include_signals=True,
            )
        else:
            rows = await self.client.get_vertices_by_ids(
                table_name,
                self.realm,
                clean_ids,
                include_embedding=False,
                include_signals=True,
            )
        return {str(r.id): r.signals for r in rows if r.signals}

    # --------------------------------------- Predicted vs. Actual Value layer

    @staticmethod
    def _is_doc_active(v: Vertex) -> bool:
        payload = v.payload if isinstance(v.payload, dict) else {}
        return payload.get("tombstoned") is not True and payload.get("tombstoned_at") is None

    def _value_half_life_seconds(self) -> float:
        days = float(self.config.value_half_life_days)
        return max(1.0, days) * 86400.0

    async def _resolve_value_target(
        self,
        target_id_or_name: Union[str, int],
        kind: str = "entity",
        *,
        space: Optional[str] = None,
    ) -> Tuple[str, str, str, Optional[str], Union[Vertex, Edge], str]:
        """Resolve *target_id_or_name* to ``(kind, table, id, name, obj, eff_space)``."""
        norm_kind, table_name = resolve_target_table(kind)
        eff_space = space if space is not None else self.space

        if norm_kind == "entity":
            vid = await self._resolve_entity_vertex_id(target_id_or_name, space=eff_space)
            obj = await self.client.get_vertex(
                "entities", self.realm, vid, include_embedding=True, include_signals=True
            )
            if obj is None:
                raise ValueError(
                    f"Entity {target_id_or_name!r} not found in realm {self.realm!r} (space={eff_space!r})."
                )
            obj_space = str(obj.space or eff_space)
            if eff_space != RESERVED_SPACE_ALL and obj_space != eff_space:
                raise ValueError(
                    f"Entity {target_id_or_name!r} does not belong to space {eff_space!r}."
                )
            name = (obj.payload or {}).get("name")
            return norm_kind, table_name, str(obj.id), (str(name) if name else None), obj, obj_space

        if norm_kind == "concept":
            c_space = self.resolve_concept_space(space)
            cid = await self._resolve_concept_vertex_id(target_id_or_name, space=space)
            obj = await self.client.get_vertex(
                "concepts", self.realm, cid, include_embedding=True, include_signals=True
            )
            if obj is None:
                raise ValueError(f"Concept {target_id_or_name!r} not found in realm {self.realm!r}.")
            obj_space = str(obj.space or c_space)
            name = (obj.payload or {}).get("name")
            return norm_kind, table_name, str(obj.id), (str(name) if name else None), obj, obj_space

        if norm_kind == "document":
            raw = str(target_id_or_name).strip()
            if not raw:
                raise ValueError("Document target must be non-empty.")
            doc_id = raw.split("/")[-1] if ("/" in raw and raw.split("/")[-1].isdigit()) else raw
            obj = None
            if doc_id.isdigit():
                obj = await self.client.get_vertex(
                    "documents", self.realm, doc_id, include_embedding=True, include_signals=True
                )
            if obj is None:
                chunk_ids = await self._resolve_document_chunk_ids(raw, space=eff_space)
                if chunk_ids:
                    obj = await self.client.get_vertex(
                        "documents",
                        self.realm,
                        chunk_ids[0],
                        include_embedding=True,
                        include_signals=True,
                    )
            if obj is None:
                raise ValueError(
                    f"Document {target_id_or_name!r} not found in realm {self.realm!r} (space={eff_space!r})."
                )
            obj_space = str(obj.space or eff_space)
            if eff_space != RESERVED_SPACE_ALL and obj_space != eff_space:
                raise ValueError(
                    f"Document {target_id_or_name!r} does not belong to space {eff_space!r}."
                )
            p = obj.payload or {}
            name = p.get("document") or p.get("doc_key") or p.get("source")
            return norm_kind, table_name, str(obj.id), (str(name) if name else None), obj, obj_space

        # relation
        raw_eid = str(target_id_or_name).strip()
        if not raw_eid:
            raise ValueError("Relation target ID must be non-empty.")
        eid = raw_eid.split("/")[-1] if "/" in raw_eid else raw_eid
        edge = await self.client.get_edge(
            "relations", self.realm, eid, include_embedding=True, include_signals=True
        )
        if edge is None:
            raise ValueError(
                f"Relation {target_id_or_name!r} not found in realm {self.realm!r}."
            )
        obj_space = str(edge.space or eff_space)
        if eff_space != RESERVED_SPACE_ALL and obj_space != eff_space:
            raise ValueError(
                f"Relation {target_id_or_name!r} does not belong to space {eff_space!r}."
            )
        return norm_kind, table_name, str(edge.id), str(edge.relation_type), edge, obj_space

    async def _collect_source_factor_for_docs(
        self,
        doc_vertices: Sequence[Vertex],
        *,
        context: Optional[str],
        eff_space: str,
        ts_now: datetime,
        domain_transfer_graph: Optional[DomainTransferGraph] = None,
        source_readings_out: Optional[List[Tuple[str, DomainTrustReading]]] = None,
    ) -> List[Tuple[AttributionContributor, float, bool]]:
        """Build Factor 1 source contributors with source-level continuous-time credit aggregation."""
        active_docs = [v for v in doc_vertices if self._is_doc_active(v)]
        if not active_docs:
            return []

        items: List[Tuple[AttributionContributor, float, bool]] = []
        seen_sources: Set[str] = set()
        seen_doc_ids: Set[str] = set()
        use_dt = domain_transfer_graph is not None and context is not None

        for dv in active_docs:
            did = str(dv.id)
            if did in seen_doc_ids:
                continue
            seen_doc_ids.add(did)
            payload = dv.payload if isinstance(dv.payload, dict) else {}
            src_name = str(payload.get("source") or "").strip()
            doc_key = str(payload.get("doc_key") or "").strip()
            label = src_name or doc_key or str(payload.get("document") or did)

            if src_name:
                if src_name in seen_sources:
                    continue
                seen_sources.add(src_name)
                siblings = await self.client.find_vertices(
                    "documents",
                    self.realm,
                    space=eff_space,
                    limit=64,
                    eq_filters={"source": src_name},
                    include_embedding=False,
                    include_signals=True,
                )
                active_siblings = [s for s in siblings if self._is_doc_active(s)]
                sig_list = [s.signals for s in active_siblings] if active_siblings else [dv.signals]
                if use_dt:
                    assert domain_transfer_graph is not None and context is not None
                    merged_sig = merge_chunk_signals(sig_list, now=ts_now)
                    reading = evaluate_domain_trust(
                        merged_sig,
                        context,
                        domain_transfer_graph,
                        now=ts_now,
                        target_table="documents",
                        target_id=did,
                    )
                    score = reading.effective_trust
                    informed = reading.has_direct_evidence or reading.has_transferred_evidence
                    if source_readings_out is not None:
                        source_readings_out.append((label, reading))
                else:
                    score, informed = aggregate_source_chunks_credit(
                        sig_list, context=context, now=ts_now
                    )
            else:
                if use_dt:
                    assert domain_transfer_graph is not None and context is not None
                    reading = evaluate_domain_trust(
                        dv.signals,
                        context,
                        domain_transfer_graph,
                        now=ts_now,
                        target_table="documents",
                        target_id=did,
                    )
                    score = reading.effective_trust
                    informed = reading.has_direct_evidence or reading.has_transferred_evidence
                    if source_readings_out is not None:
                        source_readings_out.append((label, reading))
                else:
                    score, informed = evaluate_contributor_credit(
                        dv.signals, context=context, now=ts_now, include_trust=True
                    )

            items.append(
                (
                    AttributionContributor(
                        table="documents",
                        id=did,
                        role="source",
                        share=1.0,
                        label=label,
                    ),
                    score,
                    informed,
                )
            )
        return items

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
        """Build a ``DomainTransferGraph`` from stored Concepts, DAG edges, and OntologySpec."""
        eff_space = space if space is not None else self.space
        eff_tau = (
            float(embedding_threshold)
            if embedding_threshold is not None
            else float(self.config.domain_transfer_embedding_threshold)
        )
        eff_hdecay = (
            float(hierarchy_decay)
            if hierarchy_decay is not None
            else float(self.config.domain_transfer_hierarchy_decay)
        )

        merged_stakes: Dict[str, str] = dict(self.config.domain_stakes or {})
        if domain_stakes:
            for k, v in domain_stakes.items():
                merged_stakes[str(k)] = str(v)

        try:
            concepts = await self.list_concepts(
                space=eff_space,
                include_dormant=False,
                include_embedding=include_embeddings,
            )
        except Exception:
            concepts = []
        try:
            hier_edges = await self.get_concept_hierarchy_edges(space=eff_space)
        except Exception:
            hier_edges = []
        try:
            assoc_edges = await self.get_concept_association_edges(space=eff_space)
        except Exception:
            assoc_edges = []
        try:
            onto_spec = await self.get_ontology_spec(space=eff_space)
        except Exception:
            onto_spec = None

        return build_domain_transfer_graph_from_records(
            concepts,
            hier_edges,
            assoc_edges,
            ontology_spec=onto_spec,
            domain_stakes=merged_stakes or None,
            embedding_threshold=eff_tau,
            hierarchy_decay=eff_hdecay,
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
        """Infer orthogonal integrity and domain-scoped competence trust for a stored target."""
        ts_now = now if now is not None else datetime.now(timezone.utc)
        norm_kind, target_table, target_id, _target_name, _target_obj, eff_space = (
            await self._resolve_value_target(target_id_or_name, kind=kind, space=space)
        )
        if norm_kind == "relation":
            raise ValueError("infer_domain_trust expects a vertex target ('entity', 'document', or 'concept').")
        dtg = (
            transfer_graph
            if transfer_graph is not None
            else await self.build_domain_transfer_graph(
                space=eff_space,
                domain_stakes=domain_stakes,
            )
        )
        if transfer_graph is not None and domain_stakes:
            dtg = DomainTransferGraph.from_dict(dtg.to_dict())
            for dom_k, st_v in domain_stakes.items():
                dtg.set_stakes(dom_k, st_v)

        eff_hops = (
            int(max_hops)
            if max_hops is not None
            else int(self.config.domain_transfer_max_hops)
        )
        eff_decay = (
            float(hop_decay)
            if hop_decay is not None
            else float(self.config.domain_transfer_hop_decay)
        )
        edge_tables = ("relations",) if target_table == "entities" else None
        return await self.client.infer_domain_trust(
            target_table,
            self.realm,
            target_id,
            domain,
            transfer_graph=dtg,
            edge_tables=edge_tables,
            endorsement_predicates=endorsement_predicates,
            max_hops=eff_hops,
            hop_decay=eff_decay,
            space=eff_space,
            now=ts_now,
        )

    async def _find_shared_hub_neighbor_ids(
        self,
        target_entity_id: str,
        neighbor_entity_ids: Sequence[str],
        *,
        eff_space: str,
        ts_now: datetime,
        min_hub_degree: int = 6,
    ) -> Set[str]:
        """Identify shared cross-document or high-degree hub entities among neighbor contributors."""
        candidates = list(dict.fromkeys(str(nid) for nid in neighbor_entity_ids if str(nid)))
        if not candidates:
            return set()

        mention_pol = RipplePolicy(
            max_hops=1,
            direction="in",
            edge_tables=("doc_mentions",),
            scope="space",
            hop_decay=1.0,
            min_magnitude=0.01,
        )
        rel_pol = RipplePolicy(
            max_hops=1,
            direction="both",
            edge_tables=("relations",),
            scope="space",
            hop_decay=1.0,
            min_magnitude=0.01,
            max_targets=min_hub_degree + 2,
        )

        target_doc_nbrs = await self.client.get_signal_neighborhood(
            "entities", self.realm, target_entity_id, policy=mention_pol, space=eff_space, now=ts_now
        )
        target_doc_ids = {
            str(v.id) for v, _ in target_doc_nbrs if v.table_name == "documents" and self._is_doc_active(v)
        }
        target_sources = {
            str((v.payload or {}).get("source") or (v.payload or {}).get("doc_key") or v.id)
            for v, _ in target_doc_nbrs
            if v.table_name == "documents" and self._is_doc_active(v)
        }

        hubs: Set[str] = set()
        for nid in candidates:
            nbr_docs = await self.client.get_signal_neighborhood(
                "entities", self.realm, nid, policy=mention_pol, space=eff_space, now=ts_now
            )
            active_docs = [
                v for v, _ in nbr_docs if v.table_name == "documents" and self._is_doc_active(v)
            ]
            if len(active_docs) >= 2:
                other_sources = {
                    str((v.payload or {}).get("source") or (v.payload or {}).get("doc_key") or v.id)
                    for v in active_docs
                    if str(v.id) not in target_doc_ids
                }
                if other_sources - target_sources:
                    hubs.add(nid)
                    continue
            nbr_rels = await self.client.get_signal_neighborhood(
                "entities", self.realm, nid, policy=rel_pol, space=eff_space, now=ts_now
            )
            if len(nbr_rels) >= min_hub_degree:
                hubs.add(nid)
        return hubs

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
        """Compute deterministic zero-LLM 3-factor predicted value ``V_hat`` and attribution."""
        ts_now = now if now is not None else datetime.now(timezone.utc)
        eff_ctx = normalize_value_context(context)
        hl_sec = self._value_half_life_seconds()

        norm_kind, target_table, target_id, target_name, target_obj, eff_space = (
            await self._resolve_value_target(target_id_or_name, kind=kind, space=space)
        )

        # Resolve optional empirical-Bayes prior mean strictly when opted in.
        eff_eb = (
            bool(use_empirical_bayes_prior)
            if use_empirical_bayes_prior is not None
            else bool(self.config.use_empirical_bayes_prior)
        )
        if prior_mean is not None:
            eff_prior_mean = float(prior_mean)
        elif eff_eb:
            pm, cnt = await self.client.get_outcome_prior_mean(
                self.realm,
                context=eff_ctx,
                space=eff_space,
                half_life_seconds=hl_sec,
                as_of=ts_now,
            )
            eff_prior_mean = pm if cnt > 0 else 0.0
        else:
            eff_prior_mean = 0.0

        # Resolve opt-in DomainTransferGraph (strictly inactive unless requested or configured).
        active_dtg: Optional[DomainTransferGraph] = None
        if eff_ctx is not None:
            if domain_transfer_graph is not None:
                active_dtg = domain_transfer_graph
            else:
                dt_enabled = (
                    bool(use_domain_transfer)
                    if use_domain_transfer is not None
                    else bool(self.config.enable_domain_transfer)
                )
                if dt_enabled:
                    active_dtg = await self.build_domain_transfer_graph(space=eff_space)

        eff_dt_hops = (
            int(domain_max_hops)
            if domain_max_hops is not None
            else int(self.config.domain_transfer_max_hops)
        )
        eff_dt_decay = (
            float(domain_hop_decay)
            if domain_hop_decay is not None
            else float(self.config.domain_transfer_hop_decay)
        )
        source_readings: List[Tuple[str, DomainTrustReading]] = []

        realized = await self.client.get_realized_value(
            self.realm,
            target_table,
            target_id,
            context=eff_ctx,
            half_life_seconds=hl_sec,
            space=eff_space,
            now=ts_now,
        )

        source_items: List[Tuple[AttributionContributor, float, bool]] = []
        concept_graph_items: List[Tuple[AttributionContributor, float, bool]] = []
        knn_items: List[Tuple[AttributionContributor, float, bool]] = []

        if norm_kind == "entity":
            # Factor 1a: provenance documents mentioning this entity.
            doc_pol = RipplePolicy(
                max_hops=1,
                direction="in",
                edge_tables=("doc_mentions",),
                scope="space",
                hop_decay=1.0,
                min_magnitude=0.01,
            )
            doc_nbrs = await self.client.get_signal_neighborhood(
                "entities", self.realm, target_id, policy=doc_pol, space=eff_space, now=ts_now
            )
            mentioning_docs = [v for v, _ in doc_nbrs if v.table_name == "documents"]
            source_items.extend(
                await self._collect_source_factor_for_docs(
                    mentioning_docs,
                    context=eff_ctx,
                    eff_space=eff_space,
                    ts_now=ts_now,
                    domain_transfer_graph=active_dtg,
                    source_readings_out=source_readings if active_dtg is not None else None,
                )
            )

            # Factor 1b (recommender/author entities) + Factor 2 (concepts & 1-2 hop neighbors).
            rec_ent_ids: Set[str] = set()
            cg_pol = build_rag_value_neighborhood_policy(
                kind="entity",
                scope="space",
                max_hops=2,
                recommender_entity_ids_out=rec_ent_ids,
                now=ts_now,
            )
            cg_nbrs = await self.client.get_signal_neighborhood(
                "entities", self.realm, target_id, policy=cg_pol, space=eff_space, now=ts_now
            )
            for nv, att in cg_nbrs:
                w = abs(float(att))
                if w <= 0.0:
                    continue
                lbl = str((nv.payload or {}).get("name") or nv.id)
                if nv.table_name == "concepts":
                    if active_dtg is not None and eff_ctx is not None:
                        c_read = evaluate_domain_trust(
                            nv.signals,
                            eff_ctx,
                            active_dtg,
                            now=ts_now,
                            target_table="concepts",
                            target_id=str(nv.id),
                        )
                        score = c_read.competence_trust
                        informed = c_read.has_direct_evidence or c_read.has_transferred_evidence
                    else:
                        score, informed = evaluate_contributor_credit(
                            nv.signals, context=eff_ctx, now=ts_now, include_trust=False
                        )
                    concept_graph_items.append(
                        (
                            AttributionContributor(
                                table="concepts",
                                id=str(nv.id),
                                role="concept",
                                share=w,
                                label=lbl,
                            ),
                            score,
                            informed,
                        )
                    )
                elif nv.table_name == "entities" and str(nv.id) in rec_ent_ids:
                    if active_dtg is not None and eff_ctx is not None:
                        s_read = await self.client.infer_domain_trust(
                            "entities",
                            self.realm,
                            nv.id,
                            eff_ctx,
                            transfer_graph=active_dtg,
                            edge_tables=("relations",),
                            endorsement_predicates=endorsement_predicates,
                            max_hops=eff_dt_hops,
                            hop_decay=eff_dt_decay,
                            space=eff_space,
                            now=ts_now,
                        )
                        score = s_read.effective_trust
                        informed = (
                            s_read.has_direct_evidence
                            or s_read.has_transferred_evidence
                            or s_read.has_multihop_evidence
                        )
                        source_readings.append((lbl, s_read))
                    else:
                        score, informed = evaluate_contributor_credit(
                            nv.signals, context=eff_ctx, now=ts_now, include_trust=True
                        )
                    source_items.append(
                        (
                            AttributionContributor(
                                table="entities",
                                id=str(nv.id),
                                role="source",
                                share=w,
                                label=lbl,
                            ),
                            score,
                            informed,
                        )
                    )
                elif nv.table_name == "entities":
                    if active_dtg is not None and eff_ctx is not None:
                        n_read = evaluate_domain_trust(
                            nv.signals,
                            eff_ctx,
                            active_dtg,
                            now=ts_now,
                            target_table="entities",
                            target_id=str(nv.id),
                        )
                        score = n_read.competence_trust
                        informed = n_read.has_direct_evidence or n_read.has_transferred_evidence
                    else:
                        score, informed = evaluate_contributor_credit(
                            nv.signals, context=eff_ctx, now=ts_now, include_trust=False
                        )
                    concept_graph_items.append(
                        (
                            AttributionContributor(
                                table="entities",
                                id=str(nv.id),
                                role="neighbor",
                                share=w,
                                label=lbl,
                            ),
                            score,
                            informed,
                        )
                    )

        elif norm_kind == "concept":
            cg_pol = build_rag_value_neighborhood_policy(
                kind="concept", scope="space", max_hops=2, now=ts_now
            )
            cg_nbrs = await self.client.get_signal_neighborhood(
                "concepts", self.realm, target_id, policy=cg_pol, space=eff_space, now=ts_now
            )
            for nv, att in cg_nbrs:
                w = abs(float(att))
                if w <= 0.0:
                    continue
                lbl = str((nv.payload or {}).get("name") or nv.id)
                if active_dtg is not None and eff_ctx is not None:
                    c_read = evaluate_domain_trust(
                        nv.signals,
                        eff_ctx,
                        active_dtg,
                        now=ts_now,
                        target_table=nv.table_name or "concepts",
                        target_id=str(nv.id),
                    )
                    score = c_read.competence_trust
                    informed = c_read.has_direct_evidence or c_read.has_transferred_evidence
                else:
                    score, informed = evaluate_contributor_credit(
                        nv.signals, context=eff_ctx, now=ts_now, include_trust=False
                    )
                concept_graph_items.append(
                    (
                        AttributionContributor(
                            table=nv.table_name or "concepts",
                            id=str(nv.id),
                            role="concept",
                            share=w,
                            label=lbl,
                        ),
                        score,
                        informed,
                    )
                )

        elif norm_kind == "document":
            assert isinstance(target_obj, Vertex)
            source_items.extend(
                await self._collect_source_factor_for_docs(
                    [target_obj],
                    context=eff_ctx,
                    eff_space=eff_space,
                    ts_now=ts_now,
                    domain_transfer_graph=active_dtg,
                    source_readings_out=source_readings if active_dtg is not None else None,
                )
            )
            ent_pol = RipplePolicy(
                max_hops=1,
                direction="out",
                edge_tables=("doc_mentions",),
                scope="space",
                hop_decay=1.0,
                min_magnitude=0.01,
            )
            ent_nbrs = await self.client.get_signal_neighborhood(
                "documents", self.realm, target_id, policy=ent_pol, space=eff_space, now=ts_now
            )
            for nv, att in ent_nbrs:
                if nv.table_name != "entities":
                    continue
                w = abs(float(att))
                lbl = str((nv.payload or {}).get("name") or nv.id)
                if active_dtg is not None and eff_ctx is not None:
                    n_read = evaluate_domain_trust(
                        nv.signals,
                        eff_ctx,
                        active_dtg,
                        now=ts_now,
                        target_table="entities",
                        target_id=str(nv.id),
                    )
                    score = n_read.competence_trust
                    informed = n_read.has_direct_evidence or n_read.has_transferred_evidence
                else:
                    score, informed = evaluate_contributor_credit(
                        nv.signals, context=eff_ctx, now=ts_now, include_trust=False
                    )
                concept_graph_items.append(
                    (
                        AttributionContributor(
                            table="entities",
                            id=str(nv.id),
                            role="neighbor",
                            share=w,
                            label=lbl,
                        ),
                        score,
                        informed,
                    )
                )

        elif norm_kind == "relation":
            assert isinstance(target_obj, Edge)
            payload = target_obj.payload if isinstance(target_obj.payload, dict) else {}
            src_chunk_ids = [str(cid) for cid in (payload.get("source_chunks") or []) if cid is not None]
            if src_chunk_ids:
                src_docs = await self.client.get_vertices_by_ids(
                    "documents",
                    self.realm,
                    src_chunk_ids,
                    include_embedding=False,
                    include_signals=True,
                )
                source_items.extend(
                    await self._collect_source_factor_for_docs(
                        src_docs,
                        context=eff_ctx,
                        eff_space=eff_space,
                        ts_now=ts_now,
                        domain_transfer_graph=active_dtg,
                        source_readings_out=source_readings if active_dtg is not None else None,
                    )
                )
            endpoints = await self.client.get_vertices_by_ids(
                "entities",
                self.realm,
                [str(target_obj.from_id), str(target_obj.to_id)],
                include_embedding=False,
                include_signals=True,
            )
            is_rec_rel = str(target_obj.relation_type or "").strip().lower() in RECOMMENDER_PREDICATES
            for ep in endpoints:
                lbl = str((ep.payload or {}).get("name") or ep.id)
                if is_rec_rel and str(ep.id) == str(target_obj.from_id):
                    if active_dtg is not None and eff_ctx is not None:
                        s_read = await self.client.infer_domain_trust(
                            "entities",
                            self.realm,
                            ep.id,
                            eff_ctx,
                            transfer_graph=active_dtg,
                            edge_tables=("relations",),
                            endorsement_predicates=endorsement_predicates,
                            max_hops=eff_dt_hops,
                            hop_decay=eff_dt_decay,
                            space=eff_space,
                            now=ts_now,
                        )
                        score = s_read.effective_trust
                        informed = (
                            s_read.has_direct_evidence
                            or s_read.has_transferred_evidence
                            or s_read.has_multihop_evidence
                        )
                        source_readings.append((lbl, s_read))
                    else:
                        score, informed = evaluate_contributor_credit(
                            ep.signals, context=eff_ctx, now=ts_now, include_trust=True
                        )
                    source_items.append(
                        (
                            AttributionContributor(
                                table="entities", id=str(ep.id), role="source", share=1.0, label=lbl
                            ),
                            score,
                            informed,
                        )
                    )
                else:
                    if active_dtg is not None and eff_ctx is not None:
                        n_read = evaluate_domain_trust(
                            ep.signals,
                            eff_ctx,
                            active_dtg,
                            now=ts_now,
                            target_table="entities",
                            target_id=str(ep.id),
                        )
                        score = n_read.competence_trust
                        informed = n_read.has_direct_evidence or n_read.has_transferred_evidence
                    else:
                        score, informed = evaluate_contributor_credit(
                            ep.signals, context=eff_ctx, now=ts_now, include_trust=False
                        )
                    concept_graph_items.append(
                        (
                            AttributionContributor(
                                table="entities", id=str(ep.id), role="neighbor", share=1.0, label=lbl
                            ),
                            score,
                            informed,
                        )
                    )

        # Factor 3: pgvector kNN similarity over previously realized items in same (realm, space).
        emb = getattr(target_obj, "embedding", None)
        if emb and knn_k > 0:
            active_where: List[tuple] = []
            if target_table == "entities":
                active_where.append(("archived_at", "is_null", None))
                if self.config.exclude_dormant_entities:
                    active_where.append(("dormant_since", "is_null", None))
            elif target_table == "documents":
                active_where.append(("tombstoned_at", "is_null", None))
            elif target_table == "concepts":
                active_where.append(("dormant_since", "is_null", None))
            elif target_table == "relations":
                active_where.extend(
                    [
                        ("dormant_since", "is_null", None),
                        ("superseded_by", "is_null", None),
                        ("t_expired", "is_null", None),
                    ]
                )
            knn_hits = await self.client.search_similar_with_realized_value(
                target_table,
                self.realm,
                emb,
                top_k=knn_k,
                context=eff_ctx,
                exclude_target_ids=[target_id],
                half_life_seconds=hl_sec,
                space=eff_space,
                is_edge=(norm_kind == "relation"),
                where=active_where or None,
                now=ts_now,
            )
            for nbr, dist, rv in knn_hits:
                sim = 1.0 - float(dist)
                if sim <= 0.0 or rv.value is None:
                    continue
                p = nbr.payload if isinstance(nbr.payload, dict) else {}
                lbl = str(p.get("name") or p.get("document") or p.get("doc_key") or nbr.id)
                knn_items.append(
                    (
                        AttributionContributor(
                            table=target_table,
                            id=str(nbr.id),
                            role="knn",
                            share=sim,
                            label=lbl,
                        ),
                        rv.value,
                        True,
                    )
                )

        domain_trust_summary: Optional[Dict[str, Any]] = None
        high_stakes_unverified = False
        min_unc: Optional[float] = None
        if active_dtg is not None and eff_ctx is not None:
            dom_stakes = active_dtg.get_stakes(eff_ctx)
            any_direct_src = any(r.has_direct_evidence for _, r in source_readings)
            high_stakes_unverified = (
                dom_stakes == "high"
                and not any_direct_src
                and realized.observation_count == 0
            )
            transferred_from = sorted(
                {
                    d
                    for _, r in source_readings
                    for d in collect_transferred_source_domains(r)
                }
            )
            if source_readings:
                if not any(
                    r.has_direct_evidence or r.has_transferred_evidence or r.has_multihop_evidence
                    for _, r in source_readings
                ) and not knn_items:
                    min_unc = 1.0
                elif high_stakes_unverified:
                    min_unc = min(r.uncertainty for _, r in source_readings)
            elif high_stakes_unverified:
                min_unc = 1.0

            domain_trust_summary = {
                "domain": active_dtg.resolve_domain(eff_ctx),
                "stakes": dom_stakes,
                "high_stakes_unverified": high_stakes_unverified,
                "transferred_from_domains": transferred_from,
                "sources": [
                    {"label": lbl, **r.to_dict()} for lbl, r in source_readings
                ],
            }

        return combine_three_factor_prediction(
            target_kind=norm_kind,
            target_table=target_table,
            target_id=target_id,
            target_name=target_name,
            context=eff_ctx,
            source_items=source_items,
            concept_graph_items=concept_graph_items,
            knn_items=knn_items,
            realized=realized,
            w_source=w_source,
            w_concept_graph=w_concept_graph,
            w_knn=w_knn,
            prior_precision=prior_precision,
            prior_mean=eff_prior_mean,
            now=ts_now,
            domain_trust=domain_trust_summary,
            high_stakes_unverified=high_stakes_unverified,
            min_uncertainty=min_unc,
        )

    async def predict_values_for_ids(
        self,
        kind: str,
        ids: Sequence[Union[str, int]],
        *,
        context: Optional[str] = None,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
        prior_mean: Optional[float] = None,
        use_empirical_bayes_prior: Optional[bool] = None,
    ) -> Dict[str, ValuePrediction]:
        """Predict values for a batch of retrieved IDs of *kind* in ``(realm, space)``."""
        clean_ids = list(dict.fromkeys(str(i) for i in ids if i is not None))
        if not clean_ids:
            return {}
        eff_eb = (
            bool(use_empirical_bayes_prior)
            if use_empirical_bayes_prior is not None
            else bool(self.config.use_empirical_bayes_prior)
        )
        batch_pm: Optional[float] = prior_mean
        if batch_pm is None and eff_eb:
            ts_now = now if now is not None else datetime.now(timezone.utc)
            eff_space = space if space is not None else self.space
            pm, cnt = await self.client.get_outcome_prior_mean(
                self.realm,
                context=normalize_value_context(context),
                space=eff_space,
                half_life_seconds=self._value_half_life_seconds(),
                as_of=ts_now,
            )
            batch_pm = pm if cnt > 0 else 0.0

        out: Dict[str, ValuePrediction] = {}
        for item_id in clean_ids:
            try:
                pred = await self.predict_value(
                    item_id,
                    kind=kind,
                    context=context,
                    space=space,
                    now=now,
                    prior_mean=batch_pm,
                    use_empirical_bayes_prior=False,
                )
                out[item_id] = pred
            except Exception as exc:
                logger.debug("predict_value skipped for %s %s: %s", kind, item_id, exc)
        return out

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
        """Capture current ``V_hat`` + attribution, append immutable outcome, and backpropagate credit."""
        ts_obs = observed_at if observed_at is not None else datetime.now(timezone.utc)
        eff_ctx = normalize_value_context(context)
        eff_actual = resolve_actual_value(actual_value, outcome_kind=outcome_kind, scale=scale)
        eff_weight = resolve_outcome_weight(outcome_kind, weight)
        eff_lr = (
            float(learning_rate)
            if learning_rate is not None
            else float(self.config.value_learning_rate)
        )
        eff_space = space if (space is not None and space != RESERVED_SPACE_ALL) else self.space

        active_dtg: Optional[DomainTransferGraph] = None
        if eff_ctx is not None:
            if domain_transfer_graph is not None:
                active_dtg = domain_transfer_graph
            else:
                dt_enabled = (
                    bool(use_domain_transfer)
                    if use_domain_transfer is not None
                    else bool(self.config.enable_domain_transfer)
                )
                if dt_enabled:
                    active_dtg = await self.build_domain_transfer_graph(space=eff_space)

        # Under domain transfer, default baseline_spillover to 0.0 so missed
        # transferred recommendations update ONLY value_credit:<target_domain>
        # and never pollute source domains, global value_credit, or trust.
        if baseline_spillover is not None:
            eff_spill = float(baseline_spillover)
        elif active_dtg is not None and eff_ctx is not None:
            eff_spill = 0.0
        else:
            eff_spill = float(self.config.value_baseline_spillover)
        hl_sec = self._value_half_life_seconds()

        # Step 1: Capture exact V_hat and attribution at the moment the outcome arrives.
        pred = await self.predict_value(
            target_id_or_name,
            kind=kind,
            context=eff_ctx,
            space=space,
            now=ts_obs,
            domain_transfer_graph=active_dtg,
        )

        # Step 2: Assemble exclusion list (protect kNN items and shared cross-domain hubs).
        eff_exclude: List[Union[str, int, Tuple[str, Union[str, int]]]] = list(exclude_ids or [])
        for c in pred.attribution:
            if c.role == "knn":
                eff_exclude.append((c.table, c.id))

        if backpropagate and exclude_shared_hubs and pred.target_kind == "entity":
            neighbor_ent_ids = [
                c.id for c in pred.attribution if c.role == "neighbor" and c.table == "entities"
            ]
            if neighbor_ent_ids:
                hub_ids = await self._find_shared_hub_neighbor_ids(
                    pred.target_id,
                    neighbor_ent_ids,
                    eff_space=eff_space,
                    ts_now=ts_obs,
                )
                for hid in sorted(hub_ids):
                    eff_exclude.append(("entities", hid))

        transferred_from: Optional[List[str]] = None
        if active_dtg is not None and pred.domain_trust:
            raw_tf = pred.domain_trust.get("transferred_from_domains")
            if isinstance(raw_tf, list) and raw_tf:
                transferred_from = [str(d) for d in raw_tf if d]

        # Step 3: Append immutable ledger row and backpropagate delta along exact attribution.
        return await self.client.record_outcome_event(
            self.realm,
            pred.target_table,
            pred.target_id,
            eff_actual,
            predicted_value=pred.predicted_value,
            context=eff_ctx,
            outcome_kind=outcome_kind,
            weight=eff_weight,
            attribution=pred.attribution,
            backpropagate=backpropagate,
            learning_rate=eff_lr,
            baseline_spillover=eff_spill,
            half_life_seconds=hl_sec,
            exclude_ids=eff_exclude,
            scale="signed",
            space=eff_space,
            observed_at=ts_obs,
            metadata=metadata,
            domain_transfer_graph=(
                active_dtg if (active_dtg is not None and damp_empirical_affinity) else None
            ),
            transferred_from_domains=transferred_from,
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
        """Return immutable outcome ledger history for a target (newest first)."""
        _, target_table, target_id, _, _, eff_space = await self._resolve_value_target(
            target_id_or_name, kind=kind, space=space
        )
        return await self.client.get_outcome_history(
            self.realm,
            target_table,
            target_id,
            context=context,
            space=eff_space,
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
        """Return MAE, RMSE, mean prediction bias, and early-vs-late MAE curve."""
        eff_space = space if space is not None else self.space
        return await self.client.get_value_calibration_stats(
            self.realm,
            context=context,
            target_table=target_table,
            space=eff_space,
            window_days=window_days,
            now=now,
        )
    # ---------------------------------------------- opt-in PGM storage helpers

    async def get_edges_for_subjects(
        self,
        subject_ids: Sequence[Union[str, int]],
        *,
        relation_types: Optional[Sequence[str]] = None,
        space: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Edge]:
        """Batch-fetch outgoing relation edges for *subject_ids* via post-graph public API."""
        if not subject_ids:
            return []
        target_space = space if space is not None else self.space
        try:
            return await self.client.get_edges_for_vertices(
                "relations",
                self.realm,
                subject_ids,
                direction="out",
                relation_types=relation_types,
                space=target_space,
                limit=limit,
                include_embedding=False,
                include_signals=bool(self.config.enable_signals),
            )
        except TableNotFoundError:
            return []

    async def get_edges_by_ids_for_pgm(
        self,
        edge_ids: Sequence[Union[str, int]],
        *,
        space: Optional[str] = None,
    ) -> List[Edge]:
        """Batch-fetch relation edges by ID for PGM compilation via post-graph public API."""
        clean_ids = [str(i) for i in edge_ids if i is not None]
        if not clean_ids:
            return []
        target_space = space if space is not None else self.space
        try:
            return await self.client.get_edges_by_ids(
                "relations",
                self.realm,
                clean_ids,
                space=target_space,
                include_embedding=False,
                include_signals=bool(self.config.enable_signals),
            )
        except TableNotFoundError:
            return []

    async def get_documents_by_ids_for_pgm(
        self,
        chunk_ids: Sequence[Union[str, int]],
        *,
        space: Optional[str] = None,
    ) -> List[Vertex]:
        """Batch-fetch document vertices by chunk ID via post-graph public API."""
        clean_ids = [str(i) for i in chunk_ids if i is not None]
        if not clean_ids:
            return []
        target_space = space if space is not None else self.space
        try:
            return await self.client.get_vertices_by_ids(
                "documents",
                self.realm,
                clean_ids,
                space=target_space,
                include_embedding=False,
                include_signals=bool(self.config.enable_signals),
            )
        except TableNotFoundError:
            return []

    async def get_all_relations_for_pgm(
        self,
        *,
        space: Optional[str] = None,
    ) -> List[Edge]:
        """Fetch all relation edges in ``(realm, space)`` via post-graph public API."""
        target_space = space if space is not None else self.space
        try:
            return await self.client.get_edges(
                "relations",
                self.realm,
                space=target_space,
                include_embedding=False,
                include_signals=bool(self.config.enable_signals),
            )
        except TableNotFoundError:
            return []

    async def get_all_documents_for_pgm(
        self,
        *,
        space: Optional[str] = None,
    ) -> List[Vertex]:
        """Fetch all document chunk vertices in ``(realm, space)`` via post-graph public API."""
        target_space = space if space is not None else self.space
        try:
            return await self.client.get_vertices(
                "documents",
                self.realm,
                space=target_space,
                include_embedding=False,
                include_signals=bool(self.config.enable_signals),
            )
        except TableNotFoundError:
            return []

    async def get_entity_concept_edges_for_pgm(
        self,
        entity_ids: Optional[Sequence[Union[str, int]]] = None,
        *,
        space: Optional[str] = None,
    ) -> List[Edge]:
        """Fetch entity-to-concept grounding edges via post-graph public API."""
        target_space = space if space is not None else self.space
        try:
            if entity_ids is not None:
                if not entity_ids:
                    return []
                return await self.client.get_edges_for_vertices(
                    "entity_concepts",
                    self.realm,
                    entity_ids,
                    direction="out",
                    space=target_space,
                    include_embedding=False,
                    include_signals=False,
                )
            return await self.client.get_edges(
                "entity_concepts",
                self.realm,
                space=target_space,
                include_embedding=False,
                include_signals=False,
            )
        except TableNotFoundError:
            return []

    async def solve_and_persist_beliefs(
        self,
        factor_graph: FactorGraph,
        *,
        space: Optional[str] = None,
        evidence: Optional[Dict[str, str]] = None,
        damping: Optional[float] = None,
        tol: float = 1e-5,
        max_iter: Optional[int] = None,
    ) -> SolveReport:
        """Solve *factor_graph* and persist converged marginals via post-graph."""
        target_space = self._require_space(space)
        return await self.client.solve_and_persist_beliefs(
            self.realm,
            factor_graph,
            space=target_space,
            evidence=evidence,
            damping=self.config.pgm_damping if damping is None else float(damping),
            tol=tol,
            max_iter=self.config.pgm_max_iter if max_iter is None else int(max_iter),
        )

    async def get_persisted_beliefs(
        self,
        var_ids: Optional[Sequence[str]] = None,
        *,
        space: Optional[str] = None,
        target_table: Optional[str] = None,
        kind: Optional[str] = None,
    ) -> List[BeliefResult]:
        """Query persisted beliefs scoped to ``(realm, space)`` via post-graph."""
        target_space = space if space is not None else self.space
        return await self.client.get_beliefs(
            self.realm,
            var_ids=var_ids,
            space=target_space,
            target_table=target_table,
            kind=kind,
        )

    async def get_most_uncertain_beliefs(
        self,
        *,
        space: Optional[str] = None,
        target_table: Optional[str] = None,
        kind: Optional[str] = None,
        limit: int = 20,
        min_conflict: Optional[float] = None,
    ) -> List[BeliefResult]:
        """Query highest-uncertainty / highest-conflict persisted beliefs via post-graph."""
        target_space = space if space is not None else self.space
        return await self.client.get_most_uncertain_variables(
            self.realm,
            space=target_space,
            target_table=target_table,
            kind=kind,
            limit=limit,
            min_conflict=min_conflict,
        )

    async def clear_persisted_beliefs(
        self,
        *,
        space: Optional[str] = None,
        clear_graph: bool = False,
    ) -> int:
        """Clear persisted beliefs for ``(realm, space)`` via post-graph."""
        target_space = space if space is not None else self.space
        return await self.client.clear_beliefs(
            self.realm,
            space=target_space,
            clear_graph=clear_graph,
        )

    async def enrich_fact_beliefs(
        self,
        beliefs: Sequence[BeliefResult],
        *,
        space: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Enrich persisted relation fact ``BeliefResult`` rows with triple metadata via post-graph."""
        if not beliefs:
            return []
        target_space = space if space is not None else self.space
        edge_ids: List[str] = []
        for b in beliefs:
            if b.target_id:
                edge_ids.append(str(b.target_id))
            elif b.var_id.startswith("edge:relations:"):
                edge_ids.append(b.var_id[len("edge:relations:") :])

        edge_map: Dict[str, Edge] = {}
        if edge_ids:
            try:
                edges = await self.client.get_edges_by_ids(
                    "relations",
                    self.realm,
                    edge_ids,
                    space=target_space,
                    include_embedding=False,
                    include_signals=False,
                )
                edge_map = {str(e.id): e for e in edges}
            except TableNotFoundError:
                edge_map = {}

        entity_ids: Set[str] = set()
        for e in edge_map.values():
            entity_ids.add(str(e.from_id))
            entity_ids.add(str(e.to_id))

        entity_names: Dict[str, str] = {}
        if entity_ids:
            try:
                verts = await self.client.get_vertices_by_ids(
                    "entities",
                    self.realm,
                    list(entity_ids),
                    space=target_space,
                    payload_fields=["name"],
                    include_embedding=False,
                    include_signals=False,
                )
                for v in verts:
                    entity_names[str(v.id)] = str((v.payload or {}).get("name") or v.id)
            except TableNotFoundError:
                entity_names = {}

        out: List[Dict[str, Any]] = []
        for b in beliefs:
            eid = str(b.target_id) if b.target_id else (
                b.var_id[len("edge:relations:") :] if b.var_id.startswith("edge:relations:") else None
            )
            edge = edge_map.get(eid) if eid else None
            payload = (edge.payload or {}) if edge is not None else {}
            item: Dict[str, Any] = {
                "var_id": b.var_id,
                "edge_id": eid,
                "subject": entity_names.get(str(edge.from_id), str(edge.from_id)) if edge else None,
                "predicate": edge.relation_type if edge else None,
                "object": entity_names.get(str(edge.to_id), str(edge.to_id)) if edge else None,
                "description": payload.get("description", "") if edge else "",
                "negated": bool(payload.get("negated", False)) if edge else False,
                "posterior_prob": round(float(b.p_true if b.p_true is not None else 0.5), 6),
                "entropy_bits": round(float(b.entropy_bits), 6),
                "conflict_score": round(float(b.conflict_score), 6),
                "solved_at": b.solved_at.isoformat() if b.solved_at else None,
            }
            out.append(item)
        return out

    # ----------------------------------------------- opt-in Bayesian Decision Layer

    def _resolve_configured_domain_stakes(self, domain: Optional[str]) -> Optional[str]:
        if domain is None or not self.config.domain_stakes:
            return None
        norm = normalize_domain_name(domain)
        for k, v in self.config.domain_stakes.items():
            if k and normalize_domain_name(str(k)) == norm:
                st = str(v or "").strip().lower()
                if st in VALID_DOMAIN_STAKES:
                    return st
        return None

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
        """Compose live PGM belief, Value Learning, and Domain Trust into a Bayes-optimal verdict."""
        ts_now = now if now is not None else datetime.now(timezone.utc)
        eff_domain = normalize_value_context(domain)
        norm_kind, _target_table, target_id, target_name, target_obj, eff_space = (
            await self._resolve_value_target(target_id_or_name, kind=kind, space=space)
        )

        # Resolve human-readable label (format relation triples via post-graph vertex lookup).
        label = target_name or str(target_id)
        if norm_kind == "relation" and isinstance(target_obj, Edge):
            try:
                eps = await self.client.get_vertices_by_ids(
                    "entities",
                    self.realm,
                    [str(target_obj.from_id), str(target_obj.to_id)],
                    space=eff_space,
                    payload_fields=["name"],
                    include_embedding=False,
                    include_signals=False,
                )
                ep_names = {
                    str(v.id): str((v.payload or {}).get("name") or v.id) for v in eps
                }
            except TableNotFoundError:
                ep_names = {}
            src_lbl = ep_names.get(str(target_obj.from_id), str(target_obj.from_id))
            tgt_lbl = ep_names.get(str(target_obj.to_id), str(target_obj.to_id))
            label = f"{src_lbl} --[{target_obj.relation_type}]--> {tgt_lbl}"

        eff_pgm = bool(use_pgm) if use_pgm is not None else bool(self.config.enable_pgm)
        eff_val = (
            bool(use_value_learning)
            if use_value_learning is not None
            else bool(self.config.enable_value_learning)
        )
        eff_dt = (
            bool(use_domain_transfer)
            if use_domain_transfer is not None
            else bool(self.config.enable_domain_transfer or transfer_graph is not None)
        )

        # 1. PGM belief (persisted belief for relation, incident relations for entity, or source doc).
        posterior_prob = 1.0
        entropy_bits = 0.0
        conflict_score = 0.0
        if eff_pgm:
            if norm_kind == "relation":
                beliefs = await self.get_persisted_beliefs(
                    var_ids=[fact_var_id(target_id)],
                    space=eff_space,
                )
                if beliefs:
                    b = beliefs[0]
                    posterior_prob = float(b.p_true if b.p_true is not None else 0.5)
                    entropy_bits = float(b.entropy_bits)
                    conflict_score = float(b.conflict_score)
            elif norm_kind == "entity":
                try:
                    incident = await self.client.get_edges_for_vertices(
                        "relations",
                        self.realm,
                        [target_id],
                        direction="both",
                        space=eff_space,
                        limit=50,
                        include_embedding=False,
                        include_signals=False,
                    )
                except TableNotFoundError:
                    incident = []
                active_ids = [
                    str(e.id)
                    for e in incident
                    if not (
                        isinstance(e.payload, dict)
                        and (e.payload.get("dormant_since") or e.payload.get("superseded_by"))
                    )
                ]
                if active_ids:
                    beliefs = await self.get_persisted_beliefs(
                        var_ids=[fact_var_id(eid) for eid in active_ids],
                        space=eff_space,
                    )
                    if beliefs:
                        posterior_prob = sum(
                            float(b.p_true if b.p_true is not None else 0.5) for b in beliefs
                        ) / len(beliefs)
                        entropy_bits = max(float(b.entropy_bits) for b in beliefs)
                        conflict_score = max(float(b.conflict_score) for b in beliefs)
            elif norm_kind == "document" and isinstance(target_obj, Vertex):
                doc_key = (target_obj.payload or {}).get("doc_key")
                if doc_key:
                    beliefs = await self.get_persisted_beliefs(
                        var_ids=[source_var_id(str(doc_key))],
                        space=eff_space,
                    )
                    if beliefs:
                        b = beliefs[0]
                        posterior_prob = float(
                            b.expected_value if b.expected_value is not None else 0.5
                        )
                        entropy_bits = float(b.entropy_bits)
                        conflict_score = float(b.conflict_score)

        # 2. DomainTransferGraph and stakes resolution.
        active_dtg: Optional[DomainTransferGraph] = None
        if transfer_graph is not None:
            active_dtg = transfer_graph
        elif eff_dt and eff_domain is not None:
            active_dtg = await self.build_domain_transfer_graph(space=eff_space)

        if stakes is not None:
            eff_stakes = str(stakes).strip().lower()
            if eff_stakes not in VALID_DOMAIN_STAKES:
                raise ValueError(
                    f"Invalid stakes {stakes!r}. Expected one of {sorted(VALID_DOMAIN_STAKES)}."
                )
        elif active_dtg is not None and eff_domain is not None:
            eff_stakes = active_dtg.get_stakes(eff_domain)
        else:
            eff_stakes = self._resolve_configured_domain_stakes(eff_domain) or "low"

        # 3. Value Learning prediction (strictly opt-in).
        pred: Optional[ValuePrediction] = None
        if eff_val:
            dtg_for_val = active_dtg
            if dtg_for_val is not None and eff_domain is not None and stakes is not None:
                dtg_for_val = DomainTransferGraph.from_dict(dtg_for_val.to_dict())
                dtg_for_val.set_stakes(eff_domain, eff_stakes)
            pred = await self.predict_value(
                target_id,
                kind=norm_kind,
                context=eff_domain,
                space=eff_space,
                now=ts_now,
                domain_transfer_graph=dtg_for_val,
                use_domain_transfer=eff_dt,
            )

        # 4. Domain Trust reading (strictly opt-in).
        dt_reading: Optional[DomainTrustReading] = None
        competence_trust: Optional[float] = None
        integrity_trust: Optional[float] = None
        high_stakes_unverified = False

        if (
            eff_domain is not None
            and (eff_dt or transfer_graph is not None)
            and norm_kind in ("entity", "document", "concept")
        ):
            dt_reading = await self.infer_domain_trust(
                target_id,
                eff_domain,
                kind=norm_kind,
                transfer_graph=active_dtg,
                domain_stakes=({eff_domain: eff_stakes} if stakes is not None else None),
                space=eff_space,
                now=ts_now,
            )
            competence_trust = float(dt_reading.competence_trust)
            integrity_trust = float(dt_reading.integrity_trust)
            if stakes is None:
                eff_stakes = dt_reading.stakes

            if pred is not None and pred.domain_trust is not None:
                has_any_direct = (
                    dt_reading.has_direct_evidence
                    or pred.observation_count > 0
                    or (
                        not pred.high_stakes_unverified
                        and bool(pred.domain_trust.get("sources"))
                    )
                )
                high_stakes_unverified = (eff_stakes == "high") and (not has_any_direct)
            else:
                high_stakes_unverified = (
                    (eff_stakes == "high")
                    and (not dt_reading.has_direct_evidence)
                    and (pred is None or pred.observation_count == 0)
                )
        elif pred is not None and pred.high_stakes_unverified:
            high_stakes_unverified = True
        elif (
            eff_stakes == "high"
            and eff_domain is not None
            and (eff_dt or transfer_graph is not None)
            and (pred is None or pred.observation_count == 0)
        ):
            high_stakes_unverified = True

        # 5. Compose predicted utility V and value uncertainty sigma_V cleanly.
        has_value_evidence = pred is not None and (
            pred.observation_count > 0
            or pred.realized_value is not None
            or abs(pred.effective_value) > 1e-9
        )
        has_dt_evidence = dt_reading is not None and (
            dt_reading.has_direct_evidence
            or dt_reading.has_transferred_evidence
            or dt_reading.has_multihop_evidence
        )

        if has_value_evidence and pred is not None:
            predicted_value = float(pred.effective_value)
            value_uncertainty = float(pred.uncertainty)
        elif has_dt_evidence and dt_reading is not None:
            predicted_value = float(dt_reading.effective_trust)
            value_uncertainty = float(dt_reading.uncertainty)
        elif norm_kind == "relation" and eff_pgm:
            predicted_value = 1.0
            value_uncertainty = 0.0
        elif pred is not None:
            predicted_value = float(pred.effective_value)
            value_uncertainty = float(pred.uncertainty)
        elif eff_pgm and not high_stakes_unverified:
            predicted_value = 1.0
            value_uncertainty = 0.0
        elif dt_reading is not None:
            predicted_value = 0.0
            value_uncertainty = float(dt_reading.uncertainty)
        else:
            predicted_value = 0.0
            value_uncertainty = 0.0

        decision_input = DecisionInput(
            item_id=f"{norm_kind}:{target_id}",
            label=label,
            domain=eff_domain,
            stakes=eff_stakes,
            posterior_prob=max(0.0, min(1.0, posterior_prob)),
            entropy_bits=max(0.0, entropy_bits),
            conflict_score=max(0.0, min(1.0, conflict_score)),
            predicted_value=max(-1.0, min(1.0, predicted_value)),
            value_uncertainty=max(0.0, value_uncertainty),
            competence_trust=competence_trust,
            integrity_trust=integrity_trust,
            high_stakes_unverified=high_stakes_unverified,
        )
        return evaluate_decision(decision_input, loss_matrices=loss_matrices)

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
        """Rank candidate targets or uncertain PGM facts by net Value of Information within *budget*."""
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
            raise ValueError(f"budget must be an integer >= 0, got {budget!r}.")
        if budget == 0:
            return []

        verdicts: List[DecisionVerdict] = []
        if candidates is not None:
            for item in candidates:
                if isinstance(item, tuple) and len(item) == 2:
                    tgt, item_kind = item[0], str(item[1])
                elif isinstance(item, Mapping) and "target" in item:
                    tgt, item_kind = item["target"], str(item.get("kind", "entity"))
                else:
                    tgt, item_kind = item, "entity"
                verdict = await self.decide(
                    tgt,
                    kind=item_kind,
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
                verdicts.append(verdict)
        else:
            target_space = space if space is not None else self.space
            beliefs = await self.get_most_uncertain_beliefs(
                space=target_space,
                target_table="relations",
                kind="fact",
                limit=max(20, budget * 4),
            )
            facts = await self.enrich_fact_beliefs(beliefs, space=target_space)
            eff_pgm = True if use_pgm is None else use_pgm
            for fact in facts:
                eid = fact.get("edge_id")
                if not eid:
                    continue
                verdict = await self.decide(
                    eid,
                    kind="relation",
                    domain=domain,
                    stakes=stakes,
                    space=target_space,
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
