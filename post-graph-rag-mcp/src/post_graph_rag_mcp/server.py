"""FastMCP server exposing bi-temporal memory tools, resources, and prompts."""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Literal

from mcp.server.fastmcp import Context, FastMCP
from post_graph_rag import (
    Concept,
    ConceptLink,
    ConceptSlot,
    DocumentMetadata,
    Entity,
    ExtractionResult,
    GraphRAG,
    OntologyProposal,
    QueryParam,
    Triple,
    format_decision_tag,
)
from post_graph_rag.models import document_key
from pydantic import BaseModel, Field

from post_graph_rag_mcp import __version__
from post_graph_rag_mcp.config import MCPServerConfig
from post_graph_rag_mcp.engine_manager import EngineManager, extract_fallback_keywords
from post_graph_rag_mcp.ingest import OrderBy, run_ingest_documents

RecallMode = Literal["mix", "local", "global", "hybrid", "naive"]

SERVER_INSTRUCTIONS = (
    "Bi-temporal project knowledge graph. "
    "(1) Call `recall` (supplying `entity_keywords`) before proposing architectural, "
    "dependency, or schema changes. "
    "(2) Call `remember` with structured `triples` (setting `functional=True` on "
    "single-valued choices like `uses_auth`, `uses_database`, `deployed_on`) whenever "
    "a project convention, migration, or preference is stated or reversed. "
    "(3) Check `active_relations_on_subjects` in `remember`'s result; if an older "
    "synonymous edge stayed active, pass its ID in `supersedes_edge_ids` on a follow-up `remember` call."
)


class TripleInput(BaseModel):
    """Structured factual assertion supplied by the host agent."""

    subject: str = Field(
        ...,
        description="Canonical subject entity name (e.g. 'AuthService', 'Calder Industries').",
    )
    predicate: str = Field(
        ...,
        description="Active snake_case relation predicate (e.g. 'uses_auth', 'deployed_on', 'has_cfo').",
    )
    object: str = Field(
        ...,
        description="Canonical object entity name or scalar configuration value (e.g. 'BetterAuth', '8080').",
    )
    description: str | None = Field(
        default=None,
        description="Contextual detail or rationale supporting this relation.",
    )
    negated: bool = Field(
        default=False,
        description="Set True when the statement asserts that this relation does NOT hold.",
    )
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Assertion confidence in [0.0, 1.0].",
    )
    valid_from: str | None = Field(
        default=None,
        description="Optional ISO-8601 date or year when world validity started (e.g. '2025-01-01').",
    )
    valid_to: str | None = Field(
        default=None,
        description="Optional ISO-8601 date or year when world validity ended.",
    )
    functional: bool = Field(
        default=False,
        description=(
            "Set True when this predicate is single-valued per subject so active prior "
            "edges with different objects are deterministically superseded."
        ),
    )


class EntityInput(BaseModel):
    """Canonical entity definition supplied by the host agent."""

    name: str = Field(..., description="Full canonical entity name.")
    type: str = Field(
        default="Concept",
        description="Entity category (e.g. 'Technology', 'Service', 'Person', 'Organization').",
    )
    description: str = Field(
        default="",
        description="Brief summary of the entity's role.",
    )
    aliases: list[str] = Field(
        default_factory=list,
        description="Alternate names, abbreviations, or surface forms for this entity.",
    )


class ConceptSlotInput(BaseModel):
    """Expected attribute or relation slot attached to a Concept."""

    name: str = Field(..., description="Canonical slot name (e.g. auth_provider, causation).")
    predicates: list[str] = Field(
        default_factory=list,
        description="Relation predicates that satisfy this slot (e.g. ['uses_auth']).",
    )
    expected_range_concept: str | None = Field(
        default=None,
        description="Optional target Concept name that the slot object should belong to.",
    )
    required: bool = Field(default=False, description="Whether missing this slot is a required gap.")
    cardinality: Literal["single", "many"] = Field(default="single")
    description: str = Field(default="")


class ConceptInput(BaseModel):
    """Semantic concept definition supplied by the host agent."""

    name: str = Field(..., description="Canonical concept name.")
    aliases: list[str] = Field(default_factory=list, description="Alternate names or synonyms.")
    kind: str = Field(
        default="taxonomic",
        description="Semantic kind (e.g. taxonomic, thematic, mechanism, risk, metric, principle).",
    )
    definition: str = Field(default="", description="Domain definition independent of any single chunk.")
    scope_in: str = Field(default="", description="Inclusion rules for grounding to this concept.")
    scope_out: str = Field(default="", description="Exclusion rules for grounding to this concept.")
    locked: bool = Field(
        default=False,
        description="When True, induction never overwrites definition, scope_in, scope_out, or kind.",
    )
    slots: list[ConceptSlotInput] = Field(
        default_factory=list,
        description="Optional expected attribute or relation slots for instances of this concept.",
    )


class ConceptLinkInput(BaseModel):
    """Typed link between two concepts (hierarchy DAG or lateral association)."""

    source: str = Field(..., description="Source concept name or ID (child for is_a/part_of).")
    target: str = Field(..., description="Target concept name or ID (parent for is_a/part_of).")
    relation_type: str = Field(
        ...,
        description="One of is_a, part_of (DAG) or contrasts_with, depends_on, relates_to (lateral).",
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    rationale: str = Field(default="", description="Reason for this semantic link (required for relates_to).")


def _normalize_iso_instant(value: str | None) -> str | None:
    """Normalize ISO-8601 UTC instants (including trailing 'Z') to '+00:00' lexical form."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    try:
        dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    except ValueError:
        return cleaned
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.isoformat()


def _format_mcp_relation(rel: dict[str, Any]) -> dict[str, Any]:
    edge_id = (
        str(rel["edge_id"])
        if rel.get("edge_id") is not None
        else (str(rel["id"]) if rel.get("id") is not None else None)
    )
    subj = rel.get("subject") if rel.get("subject") is not None else rel.get("src_id")
    pred = rel.get("predicate") if rel.get("predicate") is not None else rel.get("relation_type")
    obj = rel.get("object") if rel.get("object") is not None else rel.get("tgt_id")
    superseded_by = (
        str(rel["superseded_by"]) if rel.get("superseded_by") is not None else None
    )
    out: dict[str, Any] = {
        "id": edge_id,
        "edge_id": edge_id,
        "subject": subj,
        "predicate": pred,
        "object": obj,
        "src_id": subj,
        "relation_type": pred,
        "tgt_id": obj,
        "description": rel.get("description", ""),
        "negated": bool(rel.get("negated", False)),
        "confidence": float(rel.get("confidence", 1.0)),
        "weight": rel.get("weight", 1),
        "valid_from": rel.get("valid_from"),
        "valid_to": rel.get("valid_to"),
        "t_created": rel.get("t_created"),
        "t_expired": rel.get("t_expired"),
        "superseded_by": superseded_by,
        "asserted_at": rel.get("asserted_at"),
        "hops": rel.get("hops", 1),
    }
    if "source_doc_keys" in rel:
        out["source_doc_keys"] = list(rel["source_doc_keys"])
    if "signals" in rel:
        out["signals"] = dict(rel["signals"])
    if "value" in rel:
        out["value"] = dict(rel["value"])
    if "posterior_prob" in rel:
        out["posterior_prob"] = float(rel["posterior_prob"])
    if "entropy_bits" in rel:
        out["entropy_bits"] = float(rel["entropy_bits"])
    if "conflict_score" in rel:
        out["conflict_score"] = float(rel["conflict_score"])
    if "source_reliabilities" in rel:
        out["source_reliabilities"] = dict(rel["source_reliabilities"])
    if "pgm_var_id" in rel:
        out["pgm_var_id"] = str(rel["pgm_var_id"])
    return out


def _format_mcp_entity(ent: dict[str, Any]) -> dict[str, Any]:
    name = ent.get("name") or ent.get("entity_name")
    etype = ent.get("type") or ent.get("entity_type")
    out: dict[str, Any] = {
        "name": name,
        "type": etype,
        "entity_name": name,
        "entity_type": etype,
        "description": ent.get("description", ""),
    }
    if ent.get("distance") is not None:
        out["distance"] = float(ent["distance"])
    if ent.get("similarity") is not None:
        out["similarity"] = float(ent["similarity"])
    if "source_doc_keys" in ent:
        out["source_doc_keys"] = list(ent["source_doc_keys"])
    if "signals" in ent:
        out["signals"] = dict(ent["signals"])
    if "value" in ent:
        out["value"] = dict(ent["value"])
    return out


def _format_mcp_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    meta = dict(chunk.get("metadata") or {})
    text = chunk.get("text") if chunk.get("text") is not None else chunk.get("content", "")
    out: dict[str, Any] = {
        "chunk_id": str(chunk["chunk_id"]) if chunk.get("chunk_id") is not None else None,
        "text": text,
        "content": text,
        "source": meta.get("source"),
        "document": meta.get("document"),
        "metadata": meta,
    }
    if chunk.get("distance") is not None:
        out["distance"] = float(chunk["distance"])
    if chunk.get("similarity") is not None:
        out["similarity"] = float(chunk["similarity"])
    if "signals" in chunk:
        out["signals"] = dict(chunk["signals"])
    if "value" in chunk:
        out["value"] = dict(chunk["value"])
    return out


async def _serialize_delta_edge(
    rag: GraphRAG,
    edge: Any,
    vertex_name_cache: dict[str, str],
) -> dict[str, Any]:
    if isinstance(edge, dict):
        return edge

    from_id = str(getattr(edge, "from_id", ""))
    to_id = str(getattr(edge, "to_id", ""))
    if from_id not in vertex_name_cache or to_id not in vertex_name_cache:
        src_v, tgt_v = await rag.store.get_relation_endpoints(edge)
        if src_v is not None:
            vertex_name_cache[from_id] = str((src_v.payload or {}).get("name") or from_id)
        if tgt_v is not None:
            vertex_name_cache[to_id] = str((tgt_v.payload or {}).get("name") or to_id)

    payload = dict(getattr(edge, "payload", None) or {})
    pred = getattr(edge, "relation_type", None)
    eid = str(getattr(edge, "id", ""))
    return {
        "id": eid,
        "edge_id": eid,
        "subject": vertex_name_cache.get(from_id, from_id),
        "predicate": pred,
        "object": vertex_name_cache.get(to_id, to_id),
        "from_id": from_id,
        "to_id": to_id,
        "description": payload.get("description", ""),
        "negated": bool(payload.get("negated", False)),
        "valid_from": payload.get("valid_from"),
        "valid_to": payload.get("valid_to"),
        "t_created": payload.get("t_created"),
        "t_expired": payload.get("t_expired"),
        "superseded_by": (
            str(payload["superseded_by"]) if payload.get("superseded_by") is not None else None
        ),
    }


def _serialize_delta_vertex(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        payload = item.get("payload") or {}
        return {
            "id": str(item.get("id", "")),
            "name": payload.get("name") or item.get("name"),
            "type": payload.get("type") or item.get("type"),
            "description": payload.get("description", ""),
            "dormant_since": payload.get("dormant_since"),
            "revived_at": payload.get("revived_at"),
            "created_at": item.get("created_at"),
        }
    payload = dict(getattr(item, "payload", None) or {})
    created_at = getattr(item, "created_at", None)
    return {
        "id": str(getattr(item, "id", "")),
        "name": payload.get("name"),
        "type": payload.get("type"),
        "description": payload.get("description", ""),
        "dormant_since": payload.get("dormant_since"),
        "revived_at": payload.get("revived_at"),
        "created_at": created_at.isoformat() if hasattr(created_at, "isoformat") else created_at,
    }


def _resolve_keywords(
    *,
    autonomous_llm_enabled: bool,
    question: str,
    entity_keywords: list[str] | None,
    theme_keywords: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    ll_kw = [k.strip() for k in (entity_keywords or []) if k and k.strip()]
    hl_kw = [k.strip() for k in (theme_keywords or []) if k and k.strip()]
    if not autonomous_llm_enabled and not ll_kw and not hl_kw:
        return extract_fallback_keywords(question)
    return (ll_kw, hl_kw)


def create_mcp_server(
    mcp_cfg: MCPServerConfig | None = None,
    manager: EngineManager | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> FastMCP:
    """Construct the ``post-graph-rag`` FastMCP server with 22 tools, 6 resources, and 3 prompts."""
    owns_manager = manager is None
    cfg = mcp_cfg or (manager.cfg if manager is not None else MCPServerConfig.from_env())
    mgr = manager if manager is not None else EngineManager(cfg)

    @asynccontextmanager
    async def _server_lifespan(_app: FastMCP) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if owns_manager:
                await mgr.close()

    mcp = FastMCP(
        "post-graph-rag",
        instructions=SERVER_INSTRUCTIONS,
        host=host,
        port=port,
        lifespan=_server_lifespan,
    )
    mcp._engine_manager = mgr  # type: ignore[attr-defined]
    mcp._mcp_config = cfg  # type: ignore[attr-defined]

    @mcp.tool()
    async def remember(
        text: str,
        triples: list[TripleInput] | None = None,
        entities: list[EntityInput] | None = None,
        source: str = "mcp:session",
        document: str | None = None,
        category: str | None = None,
        space: str | None = None,
        supersedes_edge_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Store an auditable statement, architectural decision, or preference with supersession.

        Always supply structured ``triples`` when recording concrete facts so extraction runs
        in zero sidecar LLM calls. Set ``functional=True`` on single-valued predicates (e.g.
        ``uses_auth``, ``uses_database``, ``deployed_on``) so older objects are automatically
        retired. Inspect ``active_relations_on_subjects`` in the returned payload and pass
        ``supersedes_edge_ids`` on a follow-up call if an older synonymous edge stayed active.
        """
        if not text or not text.strip():
            raise ValueError("Parameter 'text' must be a non-empty string.")

        target_space = space or cfg.default_space
        doc_title = (
            document.strip()
            if (document and document.strip())
            else f"mem-{hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}"
        )
        doc_key_val = document_key(source, doc_title)

        parsed_triples = [
            t if isinstance(t, TripleInput) else TripleInput.model_validate(t)
            for t in (triples or [])
        ]
        parsed_entities = [
            e if isinstance(e, EntityInput) else EntityInput.model_validate(e)
            for e in (entities or [])
        ]

        rag = await mgr.get_rag()

        dynamic_functional = [
            t.predicate for t in parsed_triples if t.functional and t.predicate.strip()
        ]
        if dynamic_functional:
            mgr.extend_rules(add_functional=dynamic_functional)

        ext_res: ExtractionResult | None
        if triples is not None or entities is not None:
            ext_res = ExtractionResult(
                entities=[
                    Entity(
                        name=e.name,
                        type=e.type,
                        description=e.description,
                        aliases=list(e.aliases),
                    )
                    for e in parsed_entities
                ],
                triples=[
                    Triple(
                        subject=t.subject,
                        predicate=t.predicate,
                        object=t.object,
                        description=t.description,
                        negated=t.negated,
                        confidence=t.confidence,
                        valid_from=t.valid_from,
                        valid_to=t.valid_to,
                    )
                    for t in parsed_triples
                ],
            )
        elif cfg.autonomous_llm_enabled:
            ext_res = None
        else:
            ext_res = ExtractionResult(entities=[], triples=[])

        meta = DocumentMetadata(
            source=source,
            document=doc_title,
            category=category,
            space=target_space,
        )
        idx_res = await rag.index_document(
            text,
            metadata=meta,
            space=target_space,
            extraction=ext_res,
        )

        added_edge_ids = [str(eid) for eid in (idx_res.get("added_edge_ids") or [])]
        superseded_details = list(idx_res.get("superseded_details") or [])
        covered_superseded = {
            str(d.get("id")) for d in superseded_details if isinstance(d, dict) and d.get("id")
        }
        for raw_sid in idx_res.get("superseded_ids") or []:
            sid_str = str(raw_sid)
            if sid_str not in covered_superseded:
                superseded_details.append({"id": sid_str})
                covered_superseded.add(sid_str)

        manually_retracted_ids: list[str] = []
        if supersedes_edge_ids:
            added_set = set(added_edge_ids)
            to_retract = [
                str(eid).strip()
                for eid in supersedes_edge_ids
                if str(eid).strip() and str(eid).strip() not in added_set
            ]
            if to_retract:
                closed_by_id = added_edge_ids[0] if added_edge_ids else "manual_retract"
                retracted = await rag.retract_relations(
                    to_retract, closed_by_id, space=target_space
                )
                manually_retracted_ids = [str(r) for r in retracted]

        subject_names: list[str] = []
        seen_subjects: set[str] = set()
        for t in parsed_triples:
            s_clean = t.subject.strip()
            if s_clean and s_clean.lower() not in seen_subjects:
                seen_subjects.add(s_clean.lower())
                subject_names.append(s_clean)
        if not subject_names:
            for ename in idx_res.get("entities") or []:
                e_clean = str(ename).strip()
                if e_clean and e_clean.lower() not in seen_subjects:
                    seen_subjects.add(e_clean.lower())
                    subject_names.append(e_clean)

        active_on_subjects = (
            await rag.active_relations_for_entities(
                subject_names,
                space=target_space,
                exclude_edge_ids=set(added_edge_ids),
                limit_per_entity=5,
            )
            if subject_names
            else {}
        )

        recorded_watermark = await rag.watermark(space=target_space)
        entities_written = max(
            int(idx_res.get("entities_extracted", 0)),
            int(idx_res.get("mentions_added", 0)),
        )

        return {
            "document_id": str(idx_res["document_id"]),
            "doc_key": doc_key_val,
            "recorded_at_watermark": recorded_watermark,
            "entities_written": entities_written,
            "relations_written": int(idx_res.get("relations_added", 0)),
            "added_edge_ids": added_edge_ids,
            "superseded_relations": superseded_details,
            "manually_retracted_ids": manually_retracted_ids,
            "active_relations_on_subjects": active_on_subjects,
        }

    @mcp.tool()
    async def recall(
        question: str,
        entity_keywords: list[str] | None = None,
        theme_keywords: list[str] | None = None,
        subqueries: list[str] | None = None,
        mode: RecallMode = "mix",
        top_k: int = 8,
        max_hops: int | None = None,
        space: str | None = None,
        synthesize: bool = False,
        use_concepts: bool = False,
        include_provenance: bool | None = None,
        value_context: str | None = None,
        use_value_ranking: bool | None = None,
        min_value: float | None = None,
        include_value_in_context: bool | None = None,
        use_pgm: bool = False,
        min_posterior_prob: float | None = None,
        include_beliefs_in_context: bool = False,
    ) -> dict[str, Any]:
        """Retrieve current truth from the knowledge graph (superseded relations excluded).

        Fuses multi-hop graph traversal, relation HNSW vector similarity, and PostgreSQL
        full-text search via Reciprocal Rank Fusion (RRF). Pass concrete ``entity_keywords``
        (service, component, or person names) to sharpen entity seeding without extra LLM calls.
        Set ``use_concepts=True`` to include semantic concept overlay bridging and dossiers.
        Set ``include_provenance=True`` to attach batched ``source_doc_keys`` to returned
        entities and relationships (defaults to ``RAG_INCLUDE_PROVENANCE``, which is False).
        Optional value parameters (``value_context``, ``use_value_ranking``, ``min_value``,
        ``include_value_in_context``) enable value-aware ranking, filtering, and tags.
        Set ``use_pgm=True`` to run lazy query-time subgraph Belief Propagation and attach
        calibrated ``posterior_prob``, ``entropy_bits``, ``conflict_score``, and
        ``source_reliabilities`` to each relationship.
        """
        if synthesize and not cfg.autonomous_llm_enabled:
            raise ValueError(
                "synthesize=True requires OPENAI_API_KEY (autonomous LLM mode). "
                "Leave synthesize=False (default) to return structured graph relations "
                "and passages directly to the host agent."
            )

        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        ll_kw, hl_kw = _resolve_keywords(
            autonomous_llm_enabled=cfg.autonomous_llm_enabled,
            question=question,
            entity_keywords=entity_keywords,
            theme_keywords=theme_keywords,
        )

        param = QueryParam(
            mode=mode,
            top_k=max(1, top_k),
            max_hops=max_hops,
            subqueries=subqueries,
            ll_keywords=ll_kw,
            hl_keywords=hl_kw,
            space=target_space,
            include_superseded=False,
            use_concepts=use_concepts,
            include_provenance=include_provenance,
            value_context=value_context,
            use_value_ranking=use_value_ranking,
            min_value=min_value,
            include_value_in_context=include_value_in_context,
            use_pgm=use_pgm,
            min_posterior_prob=min_posterior_prob,
            include_beliefs_in_context=include_beliefs_in_context,
        )

        data_res = await rag.query_data(question, param=param)
        data = data_res["data"]
        wm = await rag.watermark(space=target_space)

        result: dict[str, Any] = {
            "watermark": wm,
            "relationships": [_format_mcp_relation(r) for r in data.get("relationships", [])],
            "entities": [_format_mcp_entity(e) for e in data.get("entities", [])],
            "chunks": [_format_mcp_chunk(c) for c in data.get("chunks", [])],
            "communities": data.get("communities", []),
            "concepts": data.get("concepts", []),
            "metadata": data_res.get("metadata", {}),
        }
        if synthesize:
            synth_res = await rag.query(question, param=param)
            if isinstance(synth_res, dict):
                result["answer"] = synth_res.get("answer")
        return result

    @mcp.tool()
    async def recall_as_of(
        question: str,
        as_of: str | None = None,
        as_believed_at: str | None = None,
        entity_keywords: list[str] | None = None,
        theme_keywords: list[str] | None = None,
        top_k: int = 8,
        space: str | None = None,
        use_concepts: bool = False,
        include_provenance: bool | None = None,
        use_pgm: bool = False,
        min_posterior_prob: float | None = None,
        include_beliefs_in_context: bool = False,
    ) -> dict[str, Any]:
        """Bi-temporal time-travel & audit query over valid time and/or belief time.

        Supply ``as_of`` (e.g. ``'2024-06-01'``) to query facts valid in the world on that
        date, and/or ``as_believed_at`` (an ISO-8601 ``recorded_at_watermark``) to audit
        what this memory store believed at that transaction instant prior to later restatements.
        When ``use_concepts=True``, concepts act strictly as a temporal-safe semantic bridge
        with current-state dossiers suppressed. Set ``include_provenance=True`` to attach
        batched ``source_doc_keys`` to returned entities and relationships (defaults to
        ``RAG_INCLUDE_PROVENANCE``). Set ``use_pgm=True`` to run temporally filtered
        subgraph Belief Propagation without incorporating future sources or mutex competitors.
        """
        norm_as_of = as_of.strip() if (as_of and as_of.strip()) else None
        norm_believed = _normalize_iso_instant(as_believed_at)
        if norm_as_of is None and norm_believed is None:
            raise ValueError(
                "recall_as_of requires at least one temporal filter: pass 'as_of' "
                "(world validity date) and/or 'as_believed_at' (ISO-8601 belief watermark)."
            )

        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        ll_kw, hl_kw = _resolve_keywords(
            autonomous_llm_enabled=cfg.autonomous_llm_enabled,
            question=question,
            entity_keywords=entity_keywords,
            theme_keywords=theme_keywords,
        )

        param = QueryParam(
            mode="mix",
            top_k=max(1, top_k),
            as_of=norm_as_of,
            as_believed_at=norm_believed,
            ll_keywords=ll_kw,
            hl_keywords=hl_kw,
            space=target_space,
            use_concepts=use_concepts,
            include_provenance=include_provenance,
            use_pgm=use_pgm,
            min_posterior_prob=min_posterior_prob,
            include_beliefs_in_context=include_beliefs_in_context,
        )

        data_res = await rag.query_data(question, param=param)
        data = data_res["data"]
        wm = await rag.watermark(space=target_space)

        return {
            "watermark": wm,
            "temporal_axes_applied": {
                "as_of": norm_as_of,
                "as_believed_at": as_believed_at.strip() if as_believed_at else None,
            },
            "relationships": [_format_mcp_relation(r) for r in data.get("relationships", [])],
            "entities": [_format_mcp_entity(e) for e in data.get("entities", [])],
            "chunks": [_format_mcp_chunk(c) for c in data.get("chunks", [])],
            "communities": data.get("communities", []),
            "concepts": data.get("concepts", []),
            "metadata": data_res.get("metadata", {}),
        }

    @mcp.tool()
    async def trace_history(
        question: str,
        entity_keywords: list[str] | None = None,
        top_k: int = 12,
        space: str | None = None,
    ) -> dict[str, Any]:
        """Trace full chronological evolution and supersession lineage (outbound and inbound).

        Returns both active ``current_relations`` and retired ``superseded_relations`` sorted
        chronologically by ``(valid_from, t_created)``, walking edges in both directions so
        object-side questions (e.g. 'Where was Clerk used?') surface retired dependencies.
        """
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        ll_kw, hl_kw = _resolve_keywords(
            autonomous_llm_enabled=cfg.autonomous_llm_enabled,
            question=question,
            entity_keywords=entity_keywords,
            theme_keywords=[question.strip()] if (not cfg.autonomous_llm_enabled and question.strip()) else None,
        )

        qp_kwargs: dict[str, Any] = {
            "mode": "mix",
            "include_superseded": True,
            "top_k": max(1, top_k),
            "ll_keywords": ll_kw,
            "hl_keywords": hl_kw,
            "space": target_space,
        }
        if "direction" in inspect.signature(QueryParam.__init__).parameters:
            qp_kwargs["direction"] = "both"

        data_res = await rag.query_data(question, param=QueryParam(**qp_kwargs))
        data = data_res["data"]

        by_edge_key: dict[str, dict[str, Any]] = {}
        fallback_seq = 0
        for raw_rel in data.get("relationships", []):
            formatted = _format_mcp_relation(raw_rel)
            key = formatted.get("id") or f"_seq_{fallback_seq}"
            fallback_seq += 1
            by_edge_key[key] = formatted

        # Ensure multi-epoch reverts (A -> B -> A) and inbound object-side edges on
        # matched entities are never collapsed by (src, pred, tgt) deduplication.
        candidate_names: list[str] = []
        seen_names: set[str] = set()
        for kw in entity_keywords or []:
            if kw and kw.strip() and kw.strip().lower() not in seen_names:
                seen_names.add(kw.strip().lower())
                candidate_names.append(kw.strip())
        for ent in data.get("entities", []):
            ename = str(ent.get("entity_name") or ent.get("name") or "").strip()
            if ename and ename.lower() not in seen_names:
                seen_names.add(ename.lower())
                candidate_names.append(ename)

        nb_params = inspect.signature(rag.store.get_neighborhood).parameters
        nb_extra: dict[str, Any] = {"direction": "both"} if "direction" in nb_params else {}
        for cname in candidate_names[: max(4, top_k)]:
            vertex = await rag.store.find_entity(cname, space=target_space)
            if vertex is None:
                continue
            for edge, src_v, tgt_v, hops in await rag.store.get_neighborhood(
                vertex.id,
                max_hops=1,
                space=target_space,
                include_superseded=True,
                max_edges=max(50, top_k * 4),
                **nb_extra,
            ):
                raw_triple = rag._format_triple(edge, src_v, tgt_v, hops=hops)
                formatted = _format_mcp_relation(raw_triple)
                key = formatted.get("id") or f"_nb_{fallback_seq}"
                fallback_seq += 1
                by_edge_key.setdefault(key, formatted)

        def _chrono_key(rel: dict[str, Any]) -> tuple[str, str, str]:
            return (
                str(rel.get("valid_from") or ""),
                str(rel.get("t_created") or ""),
                str(rel.get("id") or ""),
            )

        all_relations = sorted(by_edge_key.values(), key=_chrono_key)
        current_relations = [r for r in all_relations if r.get("superseded_by") is None]
        superseded_relations = [r for r in all_relations if r.get("superseded_by") is not None]
        wm = await rag.watermark(space=target_space)

        return {
            "watermark": wm,
            "current_relations": current_relations,
            "superseded_relations": superseded_relations,
            "timeline": all_relations,
            "total_epochs": len(all_relations),
            "entities": [_format_mcp_entity(e) for e in data.get("entities", [])],
            "chunks": [_format_mcp_chunk(c) for c in data.get("chunks", [])],
        }

    @mcp.tool()
    async def ingest_documents(
        paths: list[str],
        glob: str = "**/*.md",
        order_by: OrderBy = "filename",
        collection: str | None = None,
        space: str | None = None,
        build_communities: bool = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Idempotently sync Markdown / ADR files from allowed workspace paths into memory.

        Deterministically orders files by ``filename`` (default, e.g. ``0001-clerk.md`` before
        ``0002-betterauth.md``), ``mtime``, or ``git_first_commit`` so newer decisions supersede
        older ones, and skips unchanged files via SHA-256 content hashes.
        """
        return await run_ingest_documents(
            mcp_cfg=cfg,
            manager=mgr,
            paths=paths,
            glob=glob,
            order_by=order_by,
            collection=collection,
            space=space,
            build_communities=build_communities,
            ctx=ctx,
        )

    @mcp.tool()
    async def changes_since(
        since: str | None = None,
        space: str | None = None,
        summary_only: bool = False,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Poll database-clock belief deltas since an ISO-8601 watermark.

        Call with ``since=None`` to obtain the initial database ``watermark``, then pass that
        watermark as ``since`` on subsequent calls to inspect newly added or superseded facts.
        """
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        if since is None or not since.strip():
            return {
                "watermark": await rag.watermark(space=target_space),
                "changes": None,
            }

        norm_since = _normalize_iso_instant(since) or since.strip()
        delta = await rag.changes_since(
            norm_since,
            space=target_space,
            summary=summary_only,
            limit=max(1, limit),
        )

        vertex_cache: dict[str, str] = {}
        new_rels = [
            await _serialize_delta_edge(rag, edge, vertex_cache)
            for edge in delta.new_relations
        ]
        sup_rels = [
            await _serialize_delta_edge(rag, edge, vertex_cache)
            for edge in delta.superseded_relations
        ]
        new_ents = [_serialize_delta_vertex(v) for v in delta.new_entities]
        dor_ents = [_serialize_delta_vertex(v) for v in delta.dormant_entities]
        rev_ents = [_serialize_delta_vertex(v) for v in delta.revived_entities]
        new_docs = list(delta.new_documents)

        changes_payload: dict[str, Any] = {
            "since": delta.since,
            "as_of": delta.as_of,
            "watermark": delta.as_of,
            "empty": delta.empty,
            "counts": dict(delta.counts),
            "communities_stale": delta.communities_stale,
            "new_relations": new_rels,
            "superseded_relations": sup_rels,
            "new_entities": new_ents,
            "dormant_entities": dor_ents,
            "revived_entities": rev_ents,
            "new_documents": new_docs,
        }

        result: dict[str, Any] = {
            "watermark": delta.as_of,
            "since": delta.since,
            "empty": delta.empty,
            "counts": dict(delta.counts),
            "communities_stale": delta.communities_stale,
            "changes": changes_payload,
        }
        if not summary_only:
            result.update(
                {
                    "new_relations": new_rels,
                    "superseded_relations": sup_rels,
                    "new_entities": new_ents,
                    "dormant_entities": dor_ents,
                    "revived_entities": rev_ents,
                    "new_documents": new_docs,
                }
            )
        return result

    @mcp.tool()
    async def configure_memory_rules(
        preset: str | None = None,
        add_functional_predicates: list[str] | None = None,
        add_exclusive_groups: list[list[str]] | None = None,
        include_diagnostics: bool = True,
        space: str | None = None,
    ) -> dict[str, Any]:
        """Inspect or extend active supersession presets, functional predicates, and diagnostics."""
        rules = mgr.extend_rules(
            preset=preset,
            add_functional=add_functional_predicates,
            add_exclusive_groups=add_exclusive_groups,
        )
        if not include_diagnostics:
            return {**rules, "diagnostics": None}

        rag = await mgr.get_rag()
        target_space = space or cfg.default_space

        coverage_rows = [dataclasses.asdict(c) for c in await rag.coverage(space=target_space)]
        dark_rows = await rag.dark_entities(space=target_space)
        doc_delta = await rag.changes_since(
            "1970-01-01T00:00:00+00:00",
            space=target_space,
            include=("documents",),
            summary=False,
            limit=200,
        )
        doc_keys = [
            str(d["doc_key"]) for d in doc_delta.new_documents if d.get("doc_key")
        ]
        doc_stats_map = await rag.documents_stats(doc_keys, space=target_space)
        serialized_doc_stats = {k: v.to_dict() for k, v in doc_stats_map.items()}

        diagnostics = {
            "space": target_space,
            "watermark": doc_delta.as_of,
            "coverage": coverage_rows,
            "dark_entities": dark_rows,
            "documents_stats": serialized_doc_stats,
        }
        return {
            **rules,
            "coverage": coverage_rows,
            "dark_entities": dark_rows,
            "documents_stats": serialized_doc_stats,
            "diagnostics": diagnostics,
        }

    @mcp.tool()
    async def tombstone_document(
        doc_key: str,
        reason: str | None = None,
        space: str | None = None,
    ) -> dict[str, Any]:
        """Soft-tombstone a document using strictly SELECT and UPDATE (zero DELETE).

        Designed for least-privilege PostgreSQL roles without DELETE privilege. Marks
        matching document chunks tombstoned so they are excluded from vector search,
        mention expansion, and provenance, withdraws their chunk IDs from relation
        sources, and refreshes entity and concept dormancy.
        """
        cleaned_key = (doc_key or "").strip()
        if not cleaned_key:
            raise ValueError("Parameter 'doc_key' must be a non-empty string.")
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        receipt = await rag.tombstone_document(
            cleaned_key,
            space=target_space,
            reason=reason,
        )
        wm = await rag.watermark(space=target_space)
        return {
            "doc_key": cleaned_key,
            "space": target_space,
            "reason": reason,
            "watermark": wm,
            **receipt,
        }

    # ----------------------------------------------------------- concept tools

    @mcp.tool()
    async def seed_concepts(
        concepts: list[ConceptInput],
        hierarchy: list[ConceptLinkInput] | None = None,
        associations: list[ConceptLinkInput] | None = None,
        space: str | None = None,
    ) -> dict[str, Any]:
        """Idempotently seed domain concepts, hierarchical DAG links (is_a/part_of), and lateral associations.

        Works without an external LLM key using the active embedding backend.
        """
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        concept_objs = [
            Concept(
                name=c.name,
                aliases=c.aliases,
                kind=c.kind,
                definition=c.definition,
                scope_in=c.scope_in,
                scope_out=c.scope_out,
                origin="seeded",
                locked=c.locked,
                slots=[
                    ConceptSlot(
                        name=s.name,
                        predicates=s.predicates,
                        expected_range_concept=s.expected_range_concept,
                        required=s.required,
                        cardinality=s.cardinality,
                        origin="seeded",
                        description=s.description,
                    )
                    for s in c.slots
                ],
            )
            for c in concepts
        ]
        hier_objs = [
            ConceptLink(
                source=link.source,
                target=link.target,
                relation_type=link.relation_type,
                confidence=link.confidence,
                rationale=link.rationale,
                origin="seeded",
            )
            for link in (hierarchy or [])
        ]
        assoc_objs = [
            ConceptLink(
                source=link.source,
                target=link.target,
                relation_type=link.relation_type,
                confidence=link.confidence,
                rationale=link.rationale,
                origin="seeded",
            )
            for link in (associations or [])
        ]
        return await rag.seed_concepts(
            concept_objs,
            hierarchy=hier_objs,
            associations=assoc_objs,
            space=target_space,
        )

    @mcp.tool()
    async def ground_to_concept(
        target_kind: Literal["entity", "relation"],
        target_id_or_name: str,
        concept: str,
        relation_type: str | None = None,
        confidence: float = 1.0,
        rationale: str = "",
        space: str | None = None,
    ) -> dict[str, Any]:
        """Attach an existing entity (by name or ID) or relation (by ID) directly to a Concept."""
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        if target_kind == "entity":
            return await rag.ground_entity_to_concept(
                target_id_or_name,
                concept,
                relation_type=relation_type or "instance_of",
                confidence=confidence,
                rationale=rationale,
                origin="seeded",
                space=target_space,
            )
        return await rag.ground_relation_to_concept(
            target_id_or_name,
            concept,
            relation_type=relation_type or "supports",
            confidence=confidence,
            rationale=rationale,
            origin="seeded",
            space=target_space,
        )

    @mcp.tool()
    async def build_concepts(
        space: str | None = None,
        synthesize_dossiers: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        """Run the 3-stage semantic concept induction, grounding, DAG wiring, and optional dossier build.

        Requires autonomous LLM mode (OPENAI_API_KEY). In zero-key mode, use ``seed_concepts``
        and ``ground_to_concept`` instead.
        """
        if not cfg.autonomous_llm_enabled:
            raise ValueError(
                "build_concepts requires OPENAI_API_KEY (autonomous LLM mode). "
                "In zero-key host-agent mode, use seed_concepts and ground_to_concept instead."
            )
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        return await rag.build_concepts(
            space=target_space,
            synthesize_dossiers=synthesize_dossiers,
            force=force,
        )

    @mcp.tool()
    async def list_concepts(
        space: str | None = None,
        kind: str | None = None,
        origin: str | None = None,
        include_dormant: bool = False,
    ) -> dict[str, Any]:
        """List semantic concepts in the active space (or realm when concept_scope='realm')."""
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        rows = await rag.list_concepts(
            space=target_space,
            include_dormant=include_dormant,
            kind=kind,
            origin=origin,
        )
        return {
            "realm": cfg.realm,
            "space": target_space,
            "count": len(rows),
            "concepts": rows,
        }

    @mcp.tool()
    async def inspect_concept(
        name_or_id: str,
        include_grounding: bool = True,
        include_dormant: bool = False,
        space: str | None = None,
    ) -> dict[str, Any]:
        """Inspect one semantic concept, including its DAG parents/children, lateral links, dossier, and grounding."""
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        res = await rag.get_concept(
            name_or_id,
            include_grounding=include_grounding,
            include_dormant=include_dormant,
            space=target_space,
        )
        if res is None:
            return {"found": False, "concept": None}
        return {"found": True, "concept": res}

    @mcp.tool()
    async def get_concept_hierarchy(
        space: str | None = None,
        include_dormant: bool = False,
    ) -> dict[str, Any]:
        """Return the full semantic concept DAG (roots, nodes, hierarchy edges, and lateral associations)."""
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        tree = await rag.get_concept_hierarchy(
            space=target_space,
            include_dormant=include_dormant,
        )
        return {
            "realm": cfg.realm,
            "space": target_space,
            **tree,
        }

    # ------------------------------------------------- ontology discovery tools

    @mcp.tool()
    async def get_ontology(space: str | None = None) -> dict[str, Any]:
        """Return the active persisted OntologySpec (rules, signatures, version) from PostgreSQL."""
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        spec = await rag.get_ontology(space=target_space)
        return {
            "realm": cfg.realm,
            "space": target_space,
            **spec.model_dump(),
        }

    @mcp.tool()
    async def discover_ontology(
        space: str | None = None,
        auto_apply: Literal["none", "safe", "all"] = "none",
        min_confidence: float | None = None,
        reconcile_existing: bool = False,
    ) -> dict[str, Any]:
        """Run hybrid graph-statistics + LLM ontology discovery over predicates, taxonomy, and slots.

        Requires autonomous LLM mode (OPENAI_API_KEY). Defaults to ``auto_apply='none'`` (read-only
        proposal with dry-run reconciliation impact counts).
        """
        if not cfg.autonomous_llm_enabled:
            raise ValueError(
                "discover_ontology requires OPENAI_API_KEY (autonomous LLM mode). "
                "In zero-key mode, construct or edit an OntologyProposal and pass it to apply_ontology, "
                "or run audit_ontology with include_llm_analysis=False."
            )
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        proposal = await rag.discover_ontology(
            space=target_space,
            auto_apply=auto_apply,
            min_confidence=min_confidence,
            reconcile_existing=reconcile_existing,
        )
        return proposal.model_dump()

    @mcp.tool()
    async def apply_ontology(
        proposal: dict[str, Any],
        min_confidence: float | None = None,
        allowed_risk_tiers: list[Literal["low", "medium", "high"]] | None = None,
        reconcile_existing: bool = False,
        space: str | None = None,
    ) -> dict[str, Any]:
        """Promote approved items from an OntologyProposal into PostgreSQL via post-graph."""
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        prop_obj = OntologyProposal.model_validate(proposal)
        return await rag.apply_ontology(
            prop_obj,
            min_confidence=min_confidence,
            allowed_risk_tiers=allowed_risk_tiers,
            reconcile_existing=reconcile_existing,
            space=target_space,
        )

    @mcp.tool()
    async def audit_ontology(
        space: str | None = None,
        include_llm_analysis: bool | None = None,
    ) -> dict[str, Any]:
        """Audit the graph against the promoted ontology (slot gaps, signatures, disjointness, coverage).

        Defaults ``include_llm_analysis`` to True when OPENAI_API_KEY is configured and False in
        zero-key mode (so structural audits always work without an external LLM key).
        """
        use_llm = (
            cfg.autonomous_llm_enabled
            if include_llm_analysis is None
            else bool(include_llm_analysis)
        )
        if use_llm and not cfg.autonomous_llm_enabled:
            raise ValueError(
                "audit_ontology(include_llm_analysis=True) requires OPENAI_API_KEY. "
                "Pass include_llm_analysis=False (or omit it) for zero-key structural auditing."
            )
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        report = await rag.audit_ontology(
            space=target_space,
            include_llm_analysis=use_llm,
        )
        return report.model_dump()

    # --------------------------------------------------------------- signals

    @mcp.tool(
        name="emit_signal",
        description=(
            "Emit an additive real-valued signal (or set/retract a direct signal) on an "
            "entity, concept, relation, document, or source (all chunks matching a doc_key, "
            "source, or document title) so it ripples across connected memory with "
            "continuous-time exponential decay."
        ),
    )
    async def emit_signal(
        target_kind: Literal["entity", "concept", "relation", "document", "source"],
        target_id: str,
        signal_name: str,
        delta: float,
        propagate: bool = True,
        half_life_seconds: float | None = None,
        squash: Literal["tanh", "softsign", "clamp"] | None = None,
        scope: Literal["space", "realm"] | None = None,
        space: str | None = None,
    ) -> dict[str, Any]:
        """Emit an additive signal pulse on a memory entity, concept, relation, document, or source.

        When ``target_kind='source'``, ``target_id`` may be a ``doc_key``, ``source``, or
        ``document`` title and the signal is emitted across every matching chunk.
        Requires ``RAG_ENABLE_SIGNALS=1`` (``RAGConfig(enable_signals=True)``) on the active realm.
        """
        from post_graph_rag.signals import build_rag_ripple_policy

        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        eff_policy = (
            build_rag_ripple_policy(
                kind=(
                    "concept"
                    if target_kind == "concept"
                    else ("document" if target_kind in ("document", "source") else "entity")
                ),
                scope=scope,
            )
            if scope is not None
            else None
        )
        if target_kind == "entity":
            receipt = await rag.emit_entity_signal(
                target_id,
                signal_name,
                delta,
                policy=eff_policy,
                half_life_seconds=half_life_seconds,
                squash=squash,
                propagate=propagate,
                space=target_space,
            )
        elif target_kind == "concept":
            receipt = await rag.emit_concept_signal(
                target_id,
                signal_name,
                delta,
                policy=eff_policy,
                half_life_seconds=half_life_seconds,
                squash=squash,
                propagate=propagate,
                space=target_space,
            )
        elif target_kind == "relation":
            receipt = await rag.emit_relation_signal(
                target_id,
                signal_name,
                delta,
                policy=eff_policy,
                half_life_seconds=half_life_seconds,
                squash=squash,
                propagate=propagate,
            )
        elif target_kind == "document":
            receipt = await rag.emit_document_signal(
                target_id,
                signal_name,
                delta,
                policy=eff_policy,
                half_life_seconds=half_life_seconds,
                squash=squash,
                propagate=propagate,
                space=target_space,
            )
        elif target_kind == "source":
            receipts = await rag.emit_source_signal(
                target_id,
                signal_name,
                delta,
                policy=eff_policy,
                half_life_seconds=half_life_seconds,
                squash=squash,
                propagate=propagate,
                space=target_space,
            )
            serialized = [r.to_dict() for r in receipts]
            return {
                "target_kind": "source",
                "target_id": target_id,
                "signal_name": signal_name,
                "space": target_space,
                "chunks_updated": len(serialized),
                "nodes_updated": sum(int(r.get("nodes_updated", 0)) for r in serialized),
                "receipts": serialized,
            }
        else:
            raise ValueError(f"Unsupported target_kind: {target_kind!r}")
        return receipt.to_dict()

    @mcp.tool(
        name="clear_signal",
        description=(
            "Retract a direct signal on an entity, concept, relation, document, or source "
            "(all chunks matching a doc_key, source, or document title) to 0.0 and ripple "
            "the exact negative delta to cancel its remaining propagated influence."
        ),
    )
    async def clear_signal(
        target_kind: Literal["entity", "concept", "relation", "document", "source"],
        target_id: str,
        signal_name: str,
        propagate: bool = True,
        space: str | None = None,
    ) -> dict[str, Any]:
        """Retract a direct signal channel on a memory node, relation, document, or source."""
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        if target_kind == "entity":
            receipt = await rag.clear_entity_signal(
                target_id, signal_name, propagate=propagate, space=target_space
            )
        elif target_kind == "concept":
            receipt = await rag.clear_concept_signal(
                target_id, signal_name, propagate=propagate, space=target_space
            )
        elif target_kind == "relation":
            receipt = await rag.clear_relation_signal(
                target_id, signal_name, propagate=propagate
            )
        elif target_kind == "document":
            receipt = await rag.clear_document_signal(
                target_id, signal_name, propagate=propagate, space=target_space
            )
        elif target_kind == "source":
            receipts = await rag.clear_source_signal(
                target_id, signal_name, propagate=propagate, space=target_space
            )
            serialized = [r.to_dict() for r in receipts]
            return {
                "target_kind": "source",
                "target_id": target_id,
                "signal_name": signal_name,
                "space": target_space,
                "chunks_updated": len(serialized),
                "nodes_updated": sum(int(r.get("nodes_updated", 0)) for r in serialized),
                "receipts": serialized,
            }
        else:
            raise ValueError(f"Unsupported target_kind: {target_kind!r}")
        return receipt.to_dict()

    @mcp.tool(
        name="get_top_by_signal",
        description=(
            "Rank entities, concepts, relations, or document chunks in PostgreSQL by their exact "
            "continuous-time decayed signal value."
        ),
    )
    async def get_top_by_signal(
        target_kind: Literal["entity", "concept", "relation", "document"],
        signal_name: str,
        limit: int = 10,
        min_value: float | None = None,
        descending: bool = True,
        space: str | None = None,
    ) -> dict[str, Any]:
        """Return the highest (or lowest) scoring entities, concepts, relations, or documents."""
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        if target_kind == "entity":
            rows = await rag.get_top_entities_by_signal(
                signal_name,
                limit=limit,
                min_value=min_value,
                descending=descending,
                space=target_space,
            )
            items = [
                {
                    "id": v.id,
                    "name": (v.payload or {}).get("name"),
                    "type": (v.payload or {}).get("type"),
                    "score": round(score, 6),
                }
                for v, score in rows
            ]
        elif target_kind == "concept":
            rows = await rag.get_top_concepts_by_signal(
                signal_name,
                limit=limit,
                min_value=min_value,
                descending=descending,
                space=target_space,
            )
            items = [
                {
                    "id": v.id,
                    "name": (v.payload or {}).get("name"),
                    "kind": (v.payload or {}).get("kind"),
                    "score": round(score, 6),
                }
                for v, score in rows
            ]
        elif target_kind == "relation":
            rows = await rag.get_top_relations_by_signal(
                signal_name,
                limit=limit,
                min_value=min_value,
                descending=descending,
                space=target_space,
            )
            items = [
                {
                    "id": e.id,
                    "from_id": e.from_id,
                    "to_id": e.to_id,
                    "relation_type": e.relation_type,
                    "score": round(score, 6),
                }
                for e, score in rows
            ]
        elif target_kind == "document":
            rows = await rag.get_top_documents_by_signal(
                signal_name,
                limit=limit,
                min_value=min_value,
                descending=descending,
                space=target_space,
            )
            items = [
                {
                    "id": v.id,
                    "document": (v.payload or {}).get("document"),
                    "source": (v.payload or {}).get("source"),
                    "doc_key": (v.payload or {}).get("doc_key"),
                    "score": round(score, 6),
                }
                for v, score in rows
            ]
        else:
            raise ValueError(f"Unsupported target_kind: {target_kind!r}")
        return {
            "target_kind": target_kind,
            "signal_name": signal_name,
            "space": target_space,
            "items": items,
        }

    @mcp.tool(
        name="infer_signals",
        description=(
            "Infer soft entity property signals from connected neighborhood evidence, or "
            "predict missing relation signals between entities on read."
        ),
    )
    async def infer_signals(
        entity_id_or_name: str,
        signal_name: str | None = None,
        target_entity: str | None = None,
        recommend_relations: bool = False,
        limit: int = 10,
        space: str | None = None,
    ) -> dict[str, Any]:
        """Infer entity signals or predicted relation signals on read.

        - Pass ``entity_id_or_name`` alone to infer all property signals on that entity.
        - Pass ``entity_id_or_name`` + ``signal_name`` to infer one entity signal.
        - Pass ``entity_id_or_name`` + ``target_entity`` + ``signal_name`` to infer a relation signal.
        - Pass ``recommend_relations=True`` + ``signal_name`` to rank recommended target entities.
        """
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        if recommend_relations:
            if not signal_name:
                raise ValueError("signal_name is required when recommend_relations=True.")
            recs = await rag.infer_relations_for_entity(
                entity_id_or_name,
                signal_name,
                limit=limit,
                space=target_space,
            )
            return {
                "mode": "recommend_relations",
                "entity": entity_id_or_name,
                "signal_name": signal_name,
                "recommendations": [r.to_dict() for r in recs],
            }
        if target_entity is not None:
            if not signal_name:
                raise ValueError("signal_name is required when target_entity is provided.")
            inf = await rag.infer_relation_signal(
                entity_id_or_name, target_entity, signal_name, space=target_space
            )
            return {"mode": "relation", **inf.to_dict()}
        if signal_name is not None:
            inf = await rag.infer_entity_signal(
                entity_id_or_name, signal_name, space=target_space
            )
            return {"mode": "entity_single", **inf.to_dict()}
        all_inf = await rag.infer_entity_signals(entity_id_or_name, space=target_space)
        return {
            "mode": "entity_all",
            "entity": entity_id_or_name,
            "signals": {k: v.to_dict() for k, v in all_inf.items()},
        }

    @mcp.tool(
        name="infer_domain_trust",
        description=(
            "Infer orthogonal integrity trust (signals['trust']) and domain-scoped competence "
            "trust (signals['value_credit:<domain>']) at read time across Concept DAG hierarchy, "
            "overlaps, hard disjoint_with barriers, and up to 2-hop endorsement chains."
        ),
    )
    async def infer_domain_trust(
        target: str,
        domain: str,
        kind: Literal["entity", "concept", "document"] = "entity",
        max_hops: int = 2,
        hop_decay: float = 0.5,
        domain_stakes: dict[str, str] | None = None,
        space: str | None = None,
    ) -> dict[str, Any]:
        """Evaluate orthogonal integrity and domain-scoped competence trust for a target."""
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        reading = await rag.infer_domain_trust(
            target,
            domain,
            kind=kind,
            max_hops=max_hops,
            hop_decay=hop_decay,
            domain_stakes=domain_stakes,
            space=target_space,
        )
        return reading.to_dict()

    # ------------------------------------------ predicted vs. actual value

    @mcp.tool(
        name="predict_value",
        description=(
            "Deterministically predict expected utility V_hat in [-1, 1] (zero LLM calls) "
            "for an entity, concept, relation, or document using source credit, concept/graph "
            "neighborhood, and pgvector kNN over previously realized items, returning V_hat, "
            "V_realized, effective_value, uncertainty, and human-readable attribution."
        ),
    )
    async def predict_value(
        target: str,
        kind: Literal["entity", "concept", "relation", "document"] = "entity",
        context: str | None = None,
        use_domain_transfer: bool = False,
        use_empirical_bayes_prior: bool | None = None,
        space: str | None = None,
    ) -> dict[str, Any]:
        """Predict utility and return realized value, uncertainty, and attribution breakdown."""
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        pred = await rag.predict_value(
            target,
            kind=kind,
            context=context,
            use_domain_transfer=use_domain_transfer,
            use_empirical_bayes_prior=use_empirical_bayes_prior,
            space=target_space,
        )
        return pred.to_dict()

    @mcp.tool(
        name="record_outcome",
        description=(
            "Record an experienced outcome (explicit rating or implicit signal) for an entity, "
            "concept, relation, or document in the immutable outcome ledger, compute prediction "
            "error delta = V_actual - V_hat, and optionally backpropagate credit along exact "
            "attribution contributors with hub protection."
        ),
    )
    async def record_outcome(
        target: str,
        actual_value: float,
        scale: Literal["signed", "unit", "stars5"] = "signed",
        kind: Literal["entity", "concept", "relation", "document"] = "entity",
        context: str | None = None,
        outcome_kind: str = "explicit",
        weight: float | None = None,
        backpropagate: bool = True,
        exclude_shared_hubs: bool = True,
        use_domain_transfer: bool = False,
        space: str | None = None,
    ) -> dict[str, Any]:
        """Record an experienced outcome and return prediction error plus credit updates."""
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        receipt = await rag.record_outcome(
            target,
            actual_value,
            kind=kind,
            context=context,
            outcome_kind=outcome_kind,
            weight=weight,
            backpropagate=backpropagate,
            exclude_shared_hubs=exclude_shared_hubs,
            scale=scale,
            use_domain_transfer=use_domain_transfer,
            space=target_space,
        )
        return receipt.to_dict()

    @mcp.tool(
        name="value_calibration_stats",
        description=(
            "Inspect value prediction calibration accuracy (MAE, RMSE, mean bias, and "
            "early-vs-late MAE learning curve) over recorded outcomes in PostgreSQL."
        ),
    )
    async def value_calibration_stats(
        context: str | None = None,
        window_days: float | None = None,
        space: str | None = None,
    ) -> dict[str, Any]:
        """Return calibration metrics across recorded outcomes in the active space."""
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        stats = await rag.value_calibration_stats(
            context=context,
            window_days=window_days,
            space=target_space,
        )
        return stats.to_dict()
    # ---------------------------------------- Probabilistic Graph Model tools

    @mcp.tool(
        name="solve_beliefs",
        description=(
            "Compile the space Factor Graph (triples, latent source reliabilities, "
            "functional/exclusive mutex constraints, and live Signals), run damped "
            "Loopy Belief Propagation, and persist converged marginals in PostgreSQL."
        ),
    )
    async def solve_beliefs(
        space: str | None = None,
        evidence: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Solve and persist full-space PGM beliefs (requires RAG_ENABLE_PGM=1)."""
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        report = await rag.solve_beliefs(space=target_space, evidence=evidence)
        return {
            "space": target_space,
            "converged": report.converged,
            "iterations": report.iterations,
            "max_delta": round(float(report.max_delta), 8),
            "elapsed_ms": round(float(report.elapsed_ms), 3),
            "num_variables": report.num_variables,
            "num_factors": report.num_factors,
            "exact_components": report.exact_components,
            "loopy_components": report.loopy_components,
        }

    @mcp.tool(
        name="most_uncertain_facts",
        description=(
            "List the highest-entropy and highest-conflict persisted factual claims "
            "for human verification or conflict adjudication."
        ),
    )
    async def most_uncertain_facts(
        limit: int = 20,
        space: str | None = None,
        min_conflict: float | None = None,
    ) -> dict[str, Any]:
        """Return top uncertain or conflicting facts persisted by ``solve_beliefs``."""
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        facts = await rag.most_uncertain_facts(
            limit=max(1, limit),
            space=target_space,
            min_conflict=min_conflict,
        )
        return {
            "space": target_space,
            "count": len(facts),
            "facts": facts,
        }

    @mcp.tool(
        name="source_reliability",
        description=(
            "Inspect inferred latent reliability E[R_d] and uncertainty for one "
            "source document (by doc_key) or all sources in the space."
        ),
    )
    async def source_reliability(
        doc_key: str | None = None,
        space: str | None = None,
    ) -> dict[str, Any]:
        """Return inferred latent source reliability from persisted PGM beliefs."""
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        res = await rag.get_source_reliability(doc_key=doc_key, space=target_space)
        if doc_key is not None:
            return {
                "space": target_space,
                "doc_key": doc_key,
                "source": res,
            }
        sources = list(res) if isinstance(res, list) else []
        return {
            "space": target_space,
            "count": len(sources),
            "sources": sources,
        }

    # ---------------------------------------------- Bayesian Decision Layer

    @mcp.tool(
        name="evaluate_decision",
        description=(
            "Compute a Bayes-optimal ACT / VERIFY / ABSTAIN verdict with exact closed-form "
            "expected utility EU(ACT), Expected Value of Perfect Information (EVPI), and net "
            "Value of Information (VoI) by composing live PGM beliefs, Value Learning, and "
            "Domain-Scoped Transferable Trust."
        ),
    )
    async def evaluate_decision(
        target: str,
        kind: Literal["entity", "concept", "relation", "document"] = "entity",
        domain: str | None = None,
        stakes: Literal["low", "medium", "high"] | None = None,
        use_pgm: bool | None = None,
        use_value_learning: bool | None = None,
        use_domain_transfer: bool | None = None,
        space: str | None = None,
    ) -> dict[str, Any]:
        """Evaluate Bayes-optimal action, expected utility, EVPI, and net VoI for a target."""
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        verdict = await rag.decide(
            target,
            kind=kind,
            domain=domain,
            stakes=stakes,
            space=target_space,
            use_pgm=use_pgm,
            use_value_learning=use_value_learning,
            use_domain_transfer=use_domain_transfer,
        )
        return {
            "space": target_space,
            "tag": format_decision_tag(verdict).strip(),
            **verdict.to_dict(),
        }

    @mcp.tool(
        name="plan_verifications",
        description=(
            "Plan an optimal active-verification queue within budget ordered by exact net "
            "Value of Information (VoI = EVPI - verify_cost). When candidates is omitted, "
            "automatically pulls the highest-uncertainty persisted PGM factual claims."
        ),
    )
    async def plan_verifications(
        candidates: list[str] | None = None,
        kind: Literal["entity", "concept", "relation", "document"] = "entity",
        domain: str | None = None,
        stakes: Literal["low", "medium", "high"] | None = None,
        budget: int = 5,
        include_zero_voi: bool = False,
        use_pgm: bool | None = None,
        use_value_learning: bool | None = None,
        use_domain_transfer: bool | None = None,
        space: str | None = None,
    ) -> dict[str, Any]:
        """Return up to budget highest-VoI verification verdicts ordered by net_voi descending."""
        rag = await mgr.get_rag()
        target_space = space or cfg.default_space
        eff_budget = max(0, int(budget))
        cand_pairs = [(c, kind) for c in candidates] if candidates is not None else None
        verdicts = await rag.plan_verifications(
            candidates=cand_pairs,
            domain=domain,
            stakes=stakes,
            budget=eff_budget,
            space=target_space,
            include_zero_voi=include_zero_voi,
            use_pgm=use_pgm,
            use_value_learning=use_value_learning,
            use_domain_transfer=use_domain_transfer,
        )
        return {
            "space": target_space,
            "budget": eff_budget,
            "count": len(verdicts),
            "verdicts": [
                {"tag": format_decision_tag(v).strip(), **v.to_dict()}
                for v in verdicts
            ],
        }

    # --------------------------------------------------------------- resources

    @mcp.resource(
        "memory://status",
        name="memory_status",
        description="Active realm, embedding fingerprint, corpus counts, and database watermark.",
        mime_type="application/json",
    )
    async def resource_memory_status() -> str:
        rag = await mgr.get_rag()
        target_space = cfg.default_space
        delta = await rag.changes_since(
            "1970-01-01T00:00:00+00:00",
            space=target_space,
            summary=True,
        )
        counts = dict(delta.counts)
        payload = {
            "server_version": __version__,
            "realm": cfg.realm,
            "space": target_space,
            "preset": mgr.preset_name,
            "storage_mode": "external_postgres" if cfg.postgres_uri else "embedded_pgserver",
            "embedding_backend": cfg.embedding_backend,
            "embedding_model": cfg.embedding_model,
            "embedding_dim": cfg.embedding_dim,
            "autonomous_llm_enabled": cfg.autonomous_llm_enabled,
            "contradiction_detection": cfg.contradiction_detection,
            "watermark": delta.as_of,
            "counts": counts,
            "active_entities": max(
                0, counts.get("new_entities", 0) - counts.get("dormant_entities", 0)
            ),
            "active_relations": max(
                0, counts.get("new_relations", 0) - counts.get("superseded_relations", 0)
            ),
            "superseded_relations": counts.get("superseded_relations", 0),
            "documents": counts.get("new_documents", 0),
        }
        return json.dumps(payload, indent=2)

    @mcp.resource(
        "memory://rules",
        name="memory_rules",
        description="Active functional predicates, exclusive predicate groups, and aliases.",
        mime_type="application/json",
    )
    async def resource_memory_rules() -> str:
        return json.dumps(mgr.get_active_rules(), indent=2)

    @mcp.resource(
        "memory://communities",
        name="memory_communities",
        description="Hierarchical community report tree for the active realm and space.",
        mime_type="application/json",
    )
    async def resource_memory_communities() -> str:
        rag = await mgr.get_rag()
        tree = await rag.get_community_tree(space=cfg.default_space)
        return json.dumps(
            {
                "realm": cfg.realm,
                "space": cfg.default_space,
                **tree,
            },
            indent=2,
        )

    @mcp.resource(
        "memory://concepts",
        name="memory_concepts",
        description="Semantic concept overlay DAG (roots, nodes, hierarchy, and lateral associations).",
        mime_type="application/json",
    )
    async def resource_memory_concepts() -> str:
        rag = await mgr.get_rag()
        tree = await rag.get_concept_hierarchy(space=cfg.default_space)
        return json.dumps(
            {
                "realm": cfg.realm,
                "space": cfg.default_space,
                **tree,
            },
            indent=2,
        )

    @mcp.resource(
        "memory://ontology",
        name="memory_ontology",
        description="Active persisted OntologySpec (functional predicates, aliases, exclusive groups, domain/range signatures).",
        mime_type="application/json",
    )
    async def resource_memory_ontology() -> str:
        rag = await mgr.get_rag()
        spec = await rag.get_ontology(space=cfg.default_space)
        return json.dumps(
            {
                "realm": cfg.realm,
                "space": cfg.default_space,
                **spec.model_dump(),
            },
            indent=2,
        )

    @mcp.resource(
        "memory://signals",
        name="memory_signals",
        description="Active registered and persisted SignalSpec definitions and signal configuration for this realm.",
        mime_type="application/json",
    )
    async def resource_memory_signals() -> str:
        rag = await mgr.get_rag()
        registered = [s.to_dict() for s in rag.list_registered_signal_specs()]
        persisted = [s.to_dict() for s in await rag.list_signal_specs()]
        return json.dumps(
            {
                "realm": cfg.realm,
                "space": cfg.default_space,
                "enable_signals": bool(rag.config.enable_signals),
                "signal_scope": rag.config.signal_scope,
                "use_signals_in_retrieval": bool(rag.config.use_signals_in_retrieval),
                "registered_specs": registered,
                "persisted_specs": persisted,
            },
            indent=2,
        )

    # ----------------------------------------------------------------- prompts

    @mcp.prompt(
        name="remember-architecture-decision",
        description="Extract structured entities and triples from an architectural decision and persist via remember.",
    )
    async def prompt_remember_architecture_decision(
        decision_summary: str = "",
        superseded_choice: str = "",
    ) -> str:
        context_line = (
            f"Decision context to record:\n{decision_summary}\n\n"
            if decision_summary.strip()
            else ""
        )
        superseded_line = (
            f"Previously active choice being replaced: {superseded_choice}\n\n"
            if superseded_choice.strip()
            else ""
        )
        return (
            f"{context_line}{superseded_line}"
            "Persist this architectural decision into project memory using the `remember` tool:\n"
            "1. Extract canonical `entities` (`name`, `type` such as 'Service' or 'Technology', "
            "`description`, and `aliases`).\n"
            "2. Extract concrete `triples` (`subject`, `predicate`, `object`, `description`, "
            "optional `valid_from`). Prefer standard functional predicates (`uses_auth`, "
            "`uses_database`, `uses_framework`, `uses_orm`, `uses_queue`, `deployed_on`, "
            "`port_is`, `api_version`) and set `functional=True` for single-valued slots.\n"
            "3. Call `remember` with `category='architecture'`.\n"
            "4. Inspect `active_relations_on_subjects` in the response. If an older synonymous "
            "predicate for the replaced technology remained active, call `remember` with "
            "`supersedes_edge_ids` to close it cleanly."
        )

    @mcp.prompt(
        name="audit-belief-state",
        description="Compare current project truth against historical valid-time and belief-time checkpoints.",
    )
    async def prompt_audit_belief_state(
        topic: str = "",
        checkpoint_timestamp: str = "",
        valid_date: str = "",
    ) -> str:
        subject_focus = topic.strip() or "the target system or entity"
        steps = [
            f"Run a bi-temporal belief and validity audit for {subject_focus}:",
            "1. Call `recall` with specific `entity_keywords` to retrieve the currently active truth.",
            "2. Call `trace_history` with the same `entity_keywords` to inspect all superseded epochs in chronological order.",
        ]
        if checkpoint_timestamp.strip():
            steps.append(
                f"3. Call `recall_as_of` with `as_believed_at='{checkpoint_timestamp.strip()}'` "
                "to reconstruct exactly what the knowledge graph believed at that transaction watermark."
            )
        if valid_date.strip():
            steps.append(
                f"4. Call `recall_as_of` with `as_of='{valid_date.strip()}'` "
                "to inspect which facts held in the world on that date."
            )
        steps.append(
            "Summarize what changed, when each belief epoch was recorded or superseded, and cite supporting documents."
        )
        return "\n".join(steps)

    @mcp.prompt(
        name="sync-adr-folder",
        description="Sync an ADR or Markdown architecture folder in chronological order with host-extracted triples.",
    )
    async def prompt_sync_adr_folder(folder_path: str = "docs/adr") -> str:
        target = folder_path.strip() or "docs/adr"
        return (
            f"Synchronize all Architecture Decision Records in `{target}` into bi-temporal memory "
            "(Zero-Key Host-Agent workflow):\n"
            f"1. List all Markdown files under `{target}` sorted in ascending lexicographic filename order "
            "(e.g. `0001-...md` before `0002-...md`) so later decisions supersede earlier ones.\n"
            "2. Read each ADR in order. Extract canonical `entities` and factual `triples` "
            "(setting `functional=True` on single-valued choices such as `uses_auth`, `uses_database`, "
            "`deployed_on`, and setting `valid_from` only when the ADR explicitly states a date).\n"
            "3. Call `remember` once per ADR passing `source=<relative_adr_path>`, `document=<adr_title>`, "
            "`category='architecture'`, `entities`, and `triples`.\n"
            "4. Check `active_relations_on_subjects` after each call; if a later ADR used a different "
            "predicate to retire an earlier ADR's choice, pass the old edge ID in `supersedes_edge_ids`.\n"
            "5. Finish by calling `trace_history` on the core services to confirm superseded decisions "
            "are closed and current choices are active."
        )

    return mcp


__all__ = [
    "EntityInput",
    "SERVER_INSTRUCTIONS",
    "TripleInput",
    "create_mcp_server",
]
