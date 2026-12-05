"""Three-stage semantic Concept induction, grounding, DAG wiring, and dossier synthesis.

Concepts form a strictly additive semantic overlay on top of the base bi-temporal
graph (entities, relations, communities). All LLM calls declare ``role="concept"``
so callers can route concept work to a dedicated model (falling back to
``community_model`` and then ``model``).
"""
from __future__ import annotations

import json
import logging
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, TypeVar

from post_graph import CyclicReferenceError, Vertex
from pydantic import BaseModel, Field

from post_graph_rag.config import RAGConfig
from post_graph_rag.graph_store import RAGGraphStore
from post_graph_rag.llm import LLMService
from post_graph_rag.models import (
    CONCEPT_ASSOCIATION_RELATIONS,
    CONCEPT_HIERARCHY_RELATIONS,
    ENTITY_CONCEPT_RELATIONS,
    RELATION_CONCEPT_RELATIONS,
    Concept,
    ConceptDossier,
)

logger = logging.getLogger(__name__)

_T = TypeVar("_T", bound=BaseModel)


# ----------------------------------------------------------------- helpers


def concept_embed_text(concept: Concept) -> str:
    """Build deterministic text for embedding a Concept vertex."""
    parts = [concept.name.strip()]
    if concept.aliases:
        parts.append("Aliases: " + ", ".join(concept.aliases))
    if concept.kind:
        parts.append(f"Kind: {concept.kind}")
    if concept.definition:
        parts.append(concept.definition.strip())
    if concept.scope_in:
        parts.append(f"Includes: {concept.scope_in.strip()}")
    if concept.dossier and concept.dossier.summary:
        parts.append(concept.dossier.summary.strip())
    return "\n".join(p for p in parts if p)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in [-1.0, 1.0], returning 0.0 on empty or zero-norm vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        fx, fy = float(x), float(y)
        dot += fx * fy
        na += fx * fx
        nb += fy * fy
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom <= 0.0:
        return 0.0
    return dot / denom


def cluster_by_embedding(
    items: Sequence[Dict[str, Any]],
    *,
    threshold: float = 0.72,
    max_cluster_size: int = 16,
) -> List[List[Dict[str, Any]]]:
    """Deterministic greedy centroid clustering over item embeddings.

    Items with similar embeddings land in the same cluster even when they never
    co-occurred in the same document or Leiden community. Items lacking an
    embedding are grouped into bounded fallback batches so nothing is dropped.
    """
    ordered = sorted(
        items,
        key=lambda it: (
            str(it.get("kind") or ""),
            str(it.get("name") or it.get("predicate") or "").lower(),
            str(it.get("id") or ""),
        ),
    )

    clusters: List[List[Dict[str, Any]]] = []
    centroids: List[List[float]] = []
    no_emb: List[Dict[str, Any]] = []

    for item in ordered:
        emb = item.get("embedding")
        if not emb:
            no_emb.append(item)
            continue
        vec = [float(x) for x in emb]
        best_idx = -1
        best_sim = -2.0
        for idx, cent in enumerate(centroids):
            if len(clusters[idx]) >= max_cluster_size:
                continue
            sim = cosine_similarity(vec, cent)
            if sim >= threshold and sim > best_sim:
                best_sim = sim
                best_idx = idx
        if best_idx >= 0:
            group = clusters[best_idx]
            n = len(group)
            group.append(item)
            centroids[best_idx] = [
                (c * n + v) / (n + 1) for c, v in zip(centroids[best_idx], vec)
            ]
        else:
            clusters.append([item])
            centroids.append(vec)

    for start in range(0, len(no_emb), max_cluster_size):
        clusters.append(no_emb[start : start + max_cluster_size])

    return clusters


def _parse_structured(raw: Any, model_cls: Type[_T]) -> Optional[_T]:
    """Coerce an LLM return value (Pydantic instance, dict, or JSON string) to *model_cls*."""
    if raw is None:
        return None
    if isinstance(raw, model_cls):
        return raw
    if isinstance(raw, BaseModel):
        try:
            return model_cls.model_validate(raw.model_dump())
        except Exception:
            return None
    if isinstance(raw, dict):
        try:
            return model_cls.model_validate(raw)
        except Exception:
            return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
        if fenced:
            text = fenced.group(1)
        else:
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                text = text[start : end + 1]
        try:
            return model_cls.model_validate(json.loads(text))
        except Exception:
            return None
    return None


# ----------------------------------------------------------- LLM schemas


class _ProposedConcept(BaseModel):
    name: str = Field(..., description="Concise canonical concept name.")
    aliases: List[str] = Field(default_factory=list)
    kind: str = Field(
        default="taxonomic",
        description="Semantic category: taxonomic, thematic, mechanism, risk, metric, or principle.",
    )
    definition: str = Field(default="", description="Clear domain-level definition.")
    scope_in: str = Field(default="", description="What clearly qualifies under this concept.")
    scope_out: str = Field(default="", description="What should be excluded from this concept.")


class _ProposedConceptLink(BaseModel):
    source: str = Field(..., description="Source concept name (child for is_a/part_of).")
    target: str = Field(..., description="Target concept name (parent for is_a/part_of).")
    relation_type: str = Field(
        ...,
        description="One of is_a, part_of, contrasts_with, depends_on, relates_to.",
    )
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    rationale: str = Field(default="", description="Short reason why these concepts link.")


class _InductionBatchResponse(BaseModel):
    concepts: List[_ProposedConcept] = Field(default_factory=list)
    links: List[_ProposedConceptLink] = Field(default_factory=list)


class _ProposedGrounding(BaseModel):
    item_id: str = Field(..., description="Exact ID of the entity or relation being grounded.")
    concept_name: str = Field(..., description="Exact canonical name of the matched concept.")
    relation_type: str = Field(
        ...,
        description=(
            "For entities: instance_of, exemplifies, or implements. "
            "For relations: supports or contradicts."
        ),
    )
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    rationale: str = Field(default="", description="Concise justification grounded in scope_in.")


class _GroundingBatchResponse(BaseModel):
    groundings: List[_ProposedGrounding] = Field(default_factory=list)


# --------------------------------------------------------------- prompts


INDUCTION_SYSTEM_PROMPT = """You are an ontology architect inducing a clean, reusable semantic Concept layer over a knowledge graph.

Given a cluster of concrete entities and/or factual relations plus any EXISTING concepts:
1. Reuse EXISTING concepts whenever an item clearly fits their scope_in and is not excluded by scope_out. Do NOT invent near-synonyms for existing concepts.
2. Propose only high-signal, generalizable concepts (typically 1 to 4 per cluster) that meaningfully abstract over multiple concrete items or capture key domain themes, mechanisms, risks, or metrics.
3. For every proposed concept provide:
   - canonical name and common aliases
   - kind (taxonomic, thematic, mechanism, risk, metric, or principle)
   - concise definition
   - explicit scope_in (what qualifies) and scope_out (what does not qualify)
4. Propose semantic links between concepts where clearly justified:
   - Hierarchical DAG edges: is_a (specialization, child -> parent) or part_of (composition, part -> whole). Never create cycles.
   - Lateral edges: contrasts_with, depends_on, or relates_to (always provide a concrete rationale).

Return strictly according to the schema.
"""

GROUNDING_SYSTEM_PROMPT = """You are grounding concrete knowledge-graph entities and relations to a set of candidate semantic Concepts.

For each item, inspect the candidate concepts' definitions, scope_in, and scope_out:
- Only emit a grounding when the item genuinely fits scope_in and does NOT violate scope_out.
- For entities, choose relation_type from: instance_of, exemplifies, implements.
- For relations (claims), choose relation_type from:
  - supports: the relation provides positive evidence or exemplifies the concept.
  - contradicts: the relation is negated, opposes, refutes, or creates tension under the concept.
- Assign calibrated confidence in [0.0, 1.0] and a concise rationale. Omit weak or speculative matches.

Return strictly according to the schema.
"""

DOSSIER_SYSTEM_PROMPT = """You are synthesizing an evidence-grounded Concept Dossier from a bi-temporal knowledge graph.

Given a Concept's identity/boundaries and all grounded entities, relations (including active, negated, and superseded claims with validity dates), and communities:
- Ground every claim strictly in the supplied evidence. Cite concrete entity or relation IDs in key_claims[*].evidence_ids.
- Never report a negated relation (marked NOT) as if it holds positively.
- Explicitly surface contradictions, opposing stances, or negated claims in tensions with supporting_ids and contradicting_ids.
- Summarize temporal_evolution using valid_from/valid_to and superseded_by chains when facts changed over time; leave empty if no temporal shift occurred.
- Populate attributes with concise key-value facets only when directly supported by evidence.

Return strictly according to the schema.
"""


# -------------------------------------------------------- ConceptBuilder


class ConceptBuilder:
    """Orchestrates the 3-stage Concept induction, grounding, and dossier pipeline."""

    def __init__(self, store: RAGGraphStore, llm: LLMService, config: RAGConfig):
        self.store = store
        self.llm = llm
        self.config = config

    async def build(
        self,
        space: Optional[str] = None,
        *,
        synthesize_dossiers: bool = False,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Run incremental 3-stage concept build for *space* (or realm when ``concept_scope='realm'``)."""
        entities, relations = await self.store.get_ungrounded_entities_and_relations(
            space=space, force=force
        )
        existing_concepts = await self.store.list_concepts(
            space=space, include_dormant=False, include_embedding=True
        )

        # Stage 1: Cluster-first induction + alias deduplication
        stage1 = await self._induce_and_dedup(
            entities, relations, existing_concepts, space=space
        )

        # Stage 2: Vector-shortlisted grounding + DAG wiring + community bridges
        stage2 = await self._ground_and_wire_dag(
            entities,
            relations,
            proposed_links=stage1["proposed_links"],
            space=space,
        )

        # Stage 3: Deterministic telemetry & dormancy + opt-in dirty-only dossier synthesis
        telemetry_res = await self.store.refresh_concept_telemetry_and_dormancy(space=space)
        dossiers_synthesized = 0
        if synthesize_dossiers:
            dossiers_synthesized = await self._synthesize_dirty_dossiers(
                space=space, force=force
            )

        active_concepts = await self.store.list_concepts(space=space, include_dormant=False)
        return {
            "concepts_total": len(active_concepts),
            "concepts_induced": stage1["induced"],
            "concepts_merged": stage1["merged"],
            "entities_grounded": stage2["entities_grounded"],
            "relations_grounded": stage2["relations_grounded"],
            "hierarchy_links": stage2["hierarchy_links"],
            "association_links": stage2["association_links"],
            "cycles_skipped": stage2["cycles_skipped"],
            "community_bridges": stage2["community_bridges"],
            "dossiers_synthesized": dossiers_synthesized,
            "telemetry": telemetry_res,
        }

    async def auto_ground_items(
        self,
        entities: Sequence[Dict[str, Any]],
        relations: Sequence[Dict[str, Any]],
        *,
        space: Optional[str] = None,
    ) -> Dict[str, int]:
        """Attach newly indexed entities/relations to already-existing concepts only.

        Never invents new concepts mid-chunk and never runs dossier synthesis inline;
        affected concepts are marked ``dirty=True`` for the next batch refresh.
        """
        existing = await self.store.list_concepts(space=space, include_dormant=False)
        if not existing:
            return {"entities_grounded": 0, "relations_grounded": 0}
        res = await self._ground_and_wire_dag(
            list(entities),
            list(relations),
            proposed_links=[],
            space=space,
            refresh_bridges=False,
        )
        return {
            "entities_grounded": res["entities_grounded"],
            "relations_grounded": res["relations_grounded"],
        }

    # ------------------------------------------------------------- Stage 1

    async def _induce_and_dedup(
        self,
        entities: Sequence[Dict[str, Any]],
        relations: Sequence[Dict[str, Any]],
        existing_vertices: Sequence[Vertex],
        *,
        space: Optional[str] = None,
    ) -> Dict[str, Any]:
        combined = list(entities) + list(relations)
        if not combined:
            return {"induced": 0, "merged": 0, "proposed_links": []}

        # Keep in-memory catalog of (Concept, embedding) for fast alias + cosine dedup.
        catalog: List[Tuple[Concept, List[float]]] = []
        for v in existing_vertices:
            c = self.store.vertex_to_concept(v)
            emb = list(v.embedding) if v.embedding is not None else await self.llm.get_embedding(concept_embed_text(c))
            catalog.append((c, emb))

        clusters = cluster_by_embedding(
            combined,
            threshold=self.config.concept_cluster_threshold,
            max_cluster_size=16,
        )

        induced = 0
        merged = 0
        proposed_links: List[_ProposedConceptLink] = []

        for cluster in clusters:
            existing_lines = [
                f"- {c.name} (kind={c.kind}, aliases={c.aliases}): {c.definition}"
                + (f" | scope_in: {c.scope_in}" if c.scope_in else "")
                + (f" | scope_out: {c.scope_out}" if c.scope_out else "")
                for c, _ in catalog[:40]
            ]
            item_lines = []
            for it in cluster:
                if it.get("kind") == "entity":
                    item_lines.append(
                        f"- Entity [{it['id']}] {it.get('name')} ({it.get('type')}): {it.get('description', '')}"[:360]
                    )
                else:
                    neg = "NOT " if it.get("negated") else ""
                    item_lines.append(
                        f"- Relation [{it['id']}] ({it.get('src_name')}) --[{neg}{it.get('predicate')}]--> "
                        f"({it.get('tgt_name')}): {it.get('description', '')}"[:360]
                    )

            user_prompt = (
                "Existing Concepts (reuse these whenever applicable):\n"
                + ("\n".join(existing_lines) if existing_lines else "None")
                + "\n\nUngrounded Cluster Items:\n"
                + "\n".join(item_lines)
            )
            try:
                raw = await self.llm.chat_completion(
                    [
                        {"role": "system", "content": INDUCTION_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format=_InductionBatchResponse,
                    role="concept",
                )
            except Exception as e:
                logger.warning("Concept induction failed for cluster (%s); skipping cluster.", str(e)[:160])
                continue

            parsed = _parse_structured(raw, _InductionBatchResponse)
            if parsed is None:
                continue

            proposed_links.extend(parsed.links)

            for prop in parsed.concepts:
                pname = (prop.name or "").strip()
                if not pname:
                    continue
                candidate = Concept(
                    name=pname,
                    aliases=list(prop.aliases or []),
                    kind=(prop.kind or "taxonomic").strip() or "taxonomic",
                    definition=(prop.definition or "").strip(),
                    scope_in=(prop.scope_in or "").strip(),
                    scope_out=(prop.scope_out or "").strip(),
                    origin="induced",
                    locked=False,
                    dirty=True,
                )
                cand_emb = await self.llm.get_embedding(concept_embed_text(candidate))

                matched_idx = self._find_duplicate(candidate, cand_emb, catalog)
                if matched_idx is not None:
                    existing_c, existing_emb = catalog[matched_idx]
                    existing_alias_lows = {existing_c.name.lower()} | {
                        a.lower() for a in existing_c.aliases
                    }
                    new_aliases = [
                        a
                        for a in (
                            ([pname] if pname.lower() != existing_c.name.lower() else [])
                            + list(candidate.aliases)
                        )
                        if a and a.strip() and a.strip().lower() not in existing_alias_lows
                    ]
                    adds_meta = (
                        not existing_c.locked
                        and (
                            (not existing_c.definition and bool(candidate.definition))
                            or (not existing_c.scope_in and bool(candidate.scope_in))
                            or (not existing_c.scope_out and bool(candidate.scope_out))
                        )
                    )
                    if new_aliases or adds_meta:
                        merge_target = Concept(
                            name=existing_c.name,
                            aliases=list(dict.fromkeys(list(existing_c.aliases) + new_aliases)),
                            kind=existing_c.kind or candidate.kind,
                            definition=existing_c.definition or candidate.definition,
                            scope_in=existing_c.scope_in or candidate.scope_in,
                            scope_out=existing_c.scope_out or candidate.scope_out,
                            origin="seeded" if existing_c.origin == "seeded" else "merged",
                            locked=existing_c.locked,
                            dirty=existing_c.dirty,
                        )
                        updated_v = await self.store.upsert_concept(
                            merge_target, existing_emb, space=space
                        )
                        catalog[matched_idx] = (self.store.vertex_to_concept(updated_v), existing_emb)
                    merged += 1
                    continue

                if len(catalog) >= self.config.max_concepts:
                    continue

                created_v = await self.store.upsert_concept(candidate, cand_emb, space=space)
                catalog.append((self.store.vertex_to_concept(created_v), cand_emb))
                induced += 1

        return {
            "induced": induced,
            "merged": merged,
            "proposed_links": proposed_links,
        }

    def _find_duplicate(
        self,
        candidate: Concept,
        cand_emb: Sequence[float],
        catalog: Sequence[Tuple[Concept, List[float]]],
    ) -> Optional[int]:
        cand_names = {candidate.name.strip().lower()} | {
            a.strip().lower() for a in candidate.aliases if a and a.strip()
        }
        best_sim_idx: Optional[int] = None
        best_sim = -1.0
        for idx, (existing, existing_emb) in enumerate(catalog):
            ex_names = {existing.name.strip().lower()} | {
                a.strip().lower() for a in existing.aliases if a and a.strip()
            }
            if cand_names & ex_names:
                return idx
            sim = cosine_similarity(cand_emb, existing_emb)
            if sim >= self.config.concept_dedup_threshold and sim > best_sim:
                best_sim = sim
                best_sim_idx = idx
        return best_sim_idx

    # ------------------------------------------------------------- Stage 2

    async def _ground_and_wire_dag(
        self,
        entities: Sequence[Dict[str, Any]],
        relations: Sequence[Dict[str, Any]],
        *,
        proposed_links: Sequence[_ProposedConceptLink],
        space: Optional[str] = None,
        refresh_bridges: bool = True,
    ) -> Dict[str, int]:
        active_vertices = await self.store.list_concepts(space=space, include_dormant=False)
        if not active_vertices:
            return {
                "entities_grounded": 0,
                "relations_grounded": 0,
                "hierarchy_links": 0,
                "association_links": 0,
                "cycles_skipped": 0,
                "community_bridges": 0,
            }

        concepts_by_name: Dict[str, Concept] = {}
        for v in active_vertices:
            c = self.store.vertex_to_concept(v)
            concepts_by_name[c.name.lower()] = c
            for alias in c.aliases:
                concepts_by_name.setdefault(alias.lower(), c)

        entities_grounded = await self._ground_batch_items(
            entities,
            item_kind="entity",
            valid_rels=ENTITY_CONCEPT_RELATIONS,
            all_concepts=[self.store.vertex_to_concept(v) for v in active_vertices],
            concepts_by_name=concepts_by_name,
            space=space,
        )
        relations_grounded = await self._ground_batch_items(
            relations,
            item_kind="relation",
            valid_rels=RELATION_CONCEPT_RELATIONS,
            all_concepts=[self.store.vertex_to_concept(v) for v in active_vertices],
            concepts_by_name=concepts_by_name,
            space=space,
        )

        hierarchy_links = 0
        association_links = 0
        cycles_skipped = 0
        # Deduplicate links proposed across multiple clusters, keeping highest confidence.
        deduped_links: Dict[Tuple[str, str, str], _ProposedConceptLink] = {}
        for link in proposed_links:
            if float(link.confidence) < self.config.concept_min_confidence:
                continue
            src = concepts_by_name.get((link.source or "").strip().lower())
            tgt = concepts_by_name.get((link.target or "").strip().lower())
            if src is None or tgt is None or src.id is None or tgt.id is None or src.id == tgt.id:
                continue
            rel = (link.relation_type or "").strip().lower()
            key = (src.id, tgt.id, rel)
            prev = deduped_links.get(key)
            if prev is None or float(link.confidence) > float(prev.confidence):
                deduped_links[key] = link

        for (src_id, tgt_id, rel), link in deduped_links.items():
            if rel in CONCEPT_HIERARCHY_RELATIONS:
                try:
                    await self.store.link_concept_hierarchy(
                        src_id,
                        tgt_id,
                        rel,
                        confidence=float(link.confidence),
                        rationale=link.rationale or "",
                        origin="induced",
                        space=space,
                    )
                    hierarchy_links += 1
                except CyclicReferenceError:
                    cycles_skipped += 1
                    logger.debug(
                        "Skipped cyclic hierarchy link %s -[%s]-> %s", link.source, rel, link.target
                    )
                except Exception as e:
                    logger.debug("Skipped hierarchy link %s -> %s: %s", link.source, link.target, e)
            elif rel in CONCEPT_ASSOCIATION_RELATIONS:
                rationale = (link.rationale or "").strip()
                if rel == "relates_to" and not rationale:
                    continue
                try:
                    await self.store.link_concept_association(
                        src_id,
                        tgt_id,
                        rel,
                        confidence=float(link.confidence),
                        rationale=rationale,
                        origin="induced",
                        space=space,
                    )
                    association_links += 1
                except Exception as e:
                    logger.debug("Skipped association link %s -> %s: %s", link.source, link.target, e)

        if hierarchy_links > 0:
            await self.store.recompute_concept_depths(space=space)

        community_bridges = 0
        if refresh_bridges:
            community_bridges = await self.store.refresh_community_concept_bridges(space=space)

        return {
            "entities_grounded": entities_grounded,
            "relations_grounded": relations_grounded,
            "hierarchy_links": hierarchy_links,
            "association_links": association_links,
            "cycles_skipped": cycles_skipped,
            "community_bridges": community_bridges,
        }

    async def _ground_batch_items(
        self,
        items: Sequence[Dict[str, Any]],
        *,
        item_kind: str,
        valid_rels: Sequence[str],
        all_concepts: Sequence[Concept],
        concepts_by_name: Dict[str, Concept],
        space: Optional[str] = None,
        batch_size: int = 12,
    ) -> int:
        if not items or not all_concepts:
            return 0
        grounded = 0
        items_by_id = {str(it["id"]): it for it in items}

        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            candidate_map: Dict[str, Concept] = {}
            if len(all_concepts) <= self.config.concept_candidate_k * 2:
                for c in all_concepts:
                    if c.id is not None:
                        candidate_map[c.id] = c
            else:
                for it in chunk:
                    emb = it.get("embedding")
                    if emb:
                        hits = await self.store.search_similar_concepts(
                            emb, top_k=self.config.concept_candidate_k, space=space
                        )
                        for cv, _dist in hits:
                            c = self.store.vertex_to_concept(cv)
                            if c.id is not None:
                                candidate_map[c.id] = c
                if not candidate_map:
                    for c in all_concepts[: self.config.concept_candidate_k]:
                        if c.id is not None:
                            candidate_map[c.id] = c

            cand_lines = [
                f"- {c.name} (kind={c.kind}): {c.definition}"
                + (f" | scope_in: {c.scope_in}" if c.scope_in else "")
                + (f" | scope_out: {c.scope_out}" if c.scope_out else "")
                for c in candidate_map.values()
            ]
            item_lines = []
            for it in chunk:
                if item_kind == "entity":
                    item_lines.append(
                        f"- ID={it['id']} | Entity: {it.get('name')} ({it.get('type')}): {it.get('description', '')}"[:360]
                    )
                else:
                    neg = "NOT " if it.get("negated") else ""
                    item_lines.append(
                        f"- ID={it['id']} | Relation: ({it.get('src_name')}) --[{neg}{it.get('predicate')}]--> "
                        f"({it.get('tgt_name')}): {it.get('description', '')}"[:360]
                    )

            user_prompt = (
                "Candidate Concepts:\n" + "\n".join(cand_lines)
                + f"\n\nItems to ground (allowed relation_type: {', '.join(valid_rels)}):\n"
                + "\n".join(item_lines)
            )
            try:
                raw = await self.llm.chat_completion(
                    [
                        {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format=_GroundingBatchResponse,
                    role="concept",
                )
            except Exception as e:
                logger.warning("Concept grounding failed for %s batch (%s); skipping.", item_kind, str(e)[:160])
                continue

            parsed = _parse_structured(raw, _GroundingBatchResponse)
            if parsed is None:
                continue

            for g in parsed.groundings:
                if float(g.confidence) < self.config.concept_min_confidence:
                    continue
                item_id = str(g.item_id or "").strip()
                if item_id not in items_by_id:
                    continue
                concept = concepts_by_name.get((g.concept_name or "").strip().lower())
                if concept is None or concept.id is None:
                    continue
                rel = (g.relation_type or "").strip().lower()
                if rel not in valid_rels:
                    rel = valid_rels[0]
                if item_kind == "entity":
                    await self.store.ground_entity_to_concept(
                        item_id,
                        concept.id,
                        rel,
                        confidence=float(g.confidence),
                        rationale=g.rationale or "",
                        origin="induced",
                        space=space,
                    )
                else:
                    await self.store.ground_relation_to_concept(
                        item_id,
                        concept.id,
                        rel,
                        confidence=float(g.confidence),
                        rationale=g.rationale or "",
                        origin="induced",
                        space=space,
                    )
                grounded += 1

        return grounded

    # ------------------------------------------------------------- Stage 3

    async def _synthesize_dirty_dossiers(
        self,
        *,
        space: Optional[str] = None,
        force: bool = False,
    ) -> int:
        concepts = await self.store.list_concepts(
            space=space,
            include_dormant=False,
            dirty_only=not force,
        )
        synthesized = 0
        for v in concepts:
            c = self.store.vertex_to_concept(v)
            if c.id is None:
                continue
            evidence_total = c.telemetry.entity_count + c.telemetry.active_relation_count
            if c.origin != "seeded" and evidence_total < self.config.concept_min_evidence:
                continue
            grounding = await self.store.get_concept_grounding(
                c.id, space=space, include_dormant=False, include_superseded=True
            )
            if not grounding["entities"] and not grounding["relations"] and not grounding["communities"]:
                continue

            body = self._render_dossier_prompt(c, grounding)
            try:
                raw = await self.llm.chat_completion(
                    [
                        {"role": "system", "content": DOSSIER_SYSTEM_PROMPT},
                        {"role": "user", "content": body},
                    ],
                    response_format=ConceptDossier,
                    role="concept",
                )
            except Exception as e:
                logger.warning(
                    "Concept dossier synthesis failed for '%s' (%s); skipping.", c.name, str(e)[:160]
                )
                continue

            dossier = _parse_structured(raw, ConceptDossier)
            if dossier is None:
                continue

            updated_concept = c.model_copy(update={"dossier": dossier, "dirty": False})
            emb = await self.llm.get_embedding(concept_embed_text(updated_concept))
            await self.store.update_concept_dossier(c.id, dossier, emb)
            synthesized += 1

        return synthesized

    @staticmethod
    def _render_dossier_prompt(concept: Concept, grounding: Dict[str, Any]) -> str:
        lines = [
            f"Concept: {concept.name} (kind={concept.kind})",
            f"Definition: {concept.definition or 'N/A'}",
        ]
        if concept.scope_in:
            lines.append(f"Scope In: {concept.scope_in}")
        if concept.scope_out:
            lines.append(f"Scope Out: {concept.scope_out}")

        lines.append("\nGrounded Entities:")
        for e in grounding["entities"][:40]:
            lines.append(
                f"- [entity:{e['id']}] {e['name']} ({e.get('type')}, {e.get('grounding_type')}, "
                f"conf={e.get('confidence')}): {e.get('description', '')}"[:360]
            )
        if not grounding["entities"]:
            lines.append("- None")

        lines.append("\nGrounded Relations (active, negated, and superseded):")
        for r in grounding["relations"][:60]:
            neg = "NOT " if r.get("negated") else ""
            sup = f" [SUPERSEDED by {r['superseded_by']}]" if r.get("superseded_by") else ""
            vf, vt = r.get("valid_from"), r.get("valid_to")
            period = ""
            if vf and vt:
                period = f" [valid {vf}..{vt}]"
            elif vf:
                period = f" [from {vf}]"
            elif vt:
                period = f" [until {vt}]"
            lines.append(
                f"- [rel:{r['id']}] stance={r.get('stance')} ({r['from_name']}) --[{neg}{r['predicate']}]--> "
                f"({r['to_name']}){period}{sup}: {r.get('description', '')}"[:400]
            )
        if not grounding["relations"]:
            lines.append("- None")

        if grounding["communities"]:
            lines.append("\nLinked Communities:")
            for comm in grounding["communities"][:15]:
                lines.append(
                    f"- [community:{comm['community_id']}] {comm.get('title')} "
                    f"(coverage={comm.get('coverage_share')}): {comm.get('summary', '')}"[:360]
                )

        return "\n".join(lines)
