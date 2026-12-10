"""Unified Automatic Ontology Discovery, Governance, Reconciliation, and Auditing.

Combines deterministic graph statistics (predicate fan-out, temporal replacement,
Jaccard overlap, vector dispersion, domain/range matrices, slot fill rates) with
targeted LLM semantic verification (``role="concept"``) across three pillars:
1. Self-configuring predicate and graph rules (functional, aliases, exclusive, signatures).
2. Self-healing concept taxonomy (merges, splits, disjointness).
3. Expected slot discovery and full structural + LLM gap/hygiene auditing.

All promoted state persists in PostgreSQL strictly via ``post-graph``.
"""
from __future__ import annotations

import logging
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from post_graph import CyclicReferenceError
from pydantic import BaseModel, Field

from post_graph_rag.concepts import (
    _parse_structured,
    cluster_by_embedding,
    concept_embed_text,
    cosine_similarity,
)
from post_graph_rag.config import RAGConfig
from post_graph_rag.extractor import date_sort_key, normalise_predicate
from post_graph_rag.graph_store import RAGGraphStore
from post_graph_rag.llm import LLMService
from post_graph_rag.models import (
    AuditFinding,
    Concept,
    ConceptMergeProposal,
    ConceptSplitProposal,
    DisjointnessProposal,
    DisjointnessViolation,
    ExclusiveGroupProposal,
    FunctionalPredicateProposal,
    OntologyAuditReport,
    OntologyCoverageSummary,
    OntologyProposal,
    OntologySpec,
    PredicateAliasProposal,
    PredicateSignatureProposal,
    ReconciliationPreview,
    SignatureViolation,
    SlotGap,
    SlotProposal,
)

logger = logging.getLogger(__name__)

_RISK_TIERS_ALL = {"low", "medium", "high"}
_RISK_TIERS_SAFE = {"low"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _relation_chronology_key(rel: Dict[str, Any]) -> Tuple[Tuple[int, int, int], str, str]:
    vf = rel.get("valid_from")
    dkey = date_sort_key(str(vf)) if vf else (0, 0, 0)
    t_created = str(rel.get("t_created") or "")
    rid = str(rel.get("id") or "").zfill(20)
    return (dkey, t_created, rid)


# ----------------------------------------------------------- LLM schemas


class _LLMPredicateDiscoveryResponse(BaseModel):
    functional_predicates: List[FunctionalPredicateProposal] = Field(default_factory=list)
    predicate_aliases: List[PredicateAliasProposal] = Field(default_factory=list)
    exclusive_groups: List[ExclusiveGroupProposal] = Field(default_factory=list)
    predicate_signatures: List[PredicateSignatureProposal] = Field(default_factory=list)


class _LLMTaxonomyDiscoveryResponse(BaseModel):
    concept_merges: List[ConceptMergeProposal] = Field(default_factory=list)
    concept_splits: List[ConceptSplitProposal] = Field(default_factory=list)
    disjointness: List[DisjointnessProposal] = Field(default_factory=list)


class _LLMSlotDiscoveryResponse(BaseModel):
    slots: List[SlotProposal] = Field(default_factory=list)


class _LLMAuditResponse(BaseModel):
    findings: List[AuditFinding] = Field(default_factory=list)
    false_positive_notes: List[str] = Field(default_factory=list)
    follow_up_questions: List[str] = Field(default_factory=list)


# --------------------------------------------------------------- prompts


PREDICATE_DISCOVERY_PROMPT = """You are an ontology engineer discovering predicate rules from a knowledge graph.

Given observed relation predicates, their graph statistics (subject fan-out, distinct subjects, temporal replacements, domain/range concept frequencies, and sample triples), plus any ALREADY PROMOTED rules:
1. functional_predicates: predicates that are inherently single-valued per subject at any given time (e.g. cfo_of, uses_auth, lives_in, deployed_on). Do NOT mark naturally multi-valued predicates like works_with, mentions, or collaborates_with as functional even if sample counts are small.
2. predicate_aliases: genuine synonymous predicates that should snap to one canonical snake_case predicate (e.g. authenticates_via -> uses_auth).
3. exclusive_groups: sets of 2+ predicates that cannot simultaneously hold between the same pair of entities (e.g. [allied_with, rivals_with]).
4. predicate_signatures: domain_concept -> predicate -> range_concept using existing Concept names when applicable, plus cardinality ('single' or 'many') and optional inverse_predicate.

Tag evidence_basis as 'statistical+llm' when supported by graph metrics, or 'llm_semantic' when inferred semantically on smaller graphs. Return strictly according to the schema.
"""

TAXONOMY_DISCOVERY_PROMPT = """You are an ontology engineer evolving a semantic Concept taxonomy.

Given active Concepts (with definitions, locked flags, sizes), statistical merge candidates (high entity/relation Jaccard overlap or cosine similarity), and statistical split candidates (concepts whose grounded items separate into distinct sub-clusters):
1. concept_merges: propose merging duplicate or redundant concepts (source_concept -> target_concept). NEVER place a locked=True concept as source_concept; merge into the locked concept instead.
2. concept_splits: propose splitting an overly broad concept into 2+ sharper child concepts with clear definitions, scope_in, scope_out, and member_entity_ids from the provided sub-clusters.
3. disjointness: propose pairs of concepts that are mutually exclusive categories (e.g. Person disjoint_with Organization, Managed Service disjoint_with Self-Hosted Library).

Return strictly according to the schema.
"""

SLOT_DISCOVERY_PROMPT = """You are an ontology engineer discovering expected attribute/relation slots for semantic Concepts.

Given active Concepts, their existing slots, observed outbound predicate frequencies across grounded entities, and sample neighborhoods:
- Propose high-signal ConceptSlot entries (name, predicates, expected_range_concept, required, cardinality, description) that instances of each Concept are expected to carry.
- Mark required=True only for genuinely core elements of that Concept (e.g., an auth_provider or database for a Service, or legal elements like duty/breach/causation/damages for a Tort Claim).
- Avoid duplicating slots already present on a Concept unless adding newly observed synonymous predicates.

Return strictly according to the schema.
"""

AUDIT_ANALYSIS_PROMPT = """You are auditing a knowledge graph against its promoted semantic ontology.

Given the OntologySpec, active Concepts (with slots), sample relations, and structural audit outputs (slot_gaps, signature_violations, disjointness_violations, coverage):
1. Identify the highest-impact semantic or implicit gaps, contradictions, or hygiene issues in findings (with concrete affected_ids, remediation steps, and a sharp follow_up_question).
2. In false_positive_notes, call out any structural gaps or violations that appear benign or inapplicable in context.
3. Provide prioritized follow_up_questions that an analyst or user should investigate next to close the most important knowledge gaps.

Return strictly according to the schema.
"""


# --------------------------------------------------------- helpers


def _compute_reconciliation_preview(
    active_relations: Sequence[Dict[str, Any]],
    functional_preds: Sequence[str],
    exclusive_groups: Sequence[Sequence[str]],
    predicate_aliases: Dict[str, str],
) -> Tuple[ReconciliationPreview, Dict[str, int], Dict[Tuple[str, ...], int]]:
    """Compute exact dry-run supersession counts for proposed functional and exclusive rules."""
    alias_map = {
        normalise_predicate(k): normalise_predicate(v)
        for k, v in predicate_aliases.items()
        if k and v
    }

    def canon(pred: str) -> str:
        np = normalise_predicate(pred)
        return alias_map.get(np, np)

    func_set = {canon(p) for p in functional_preds if p}
    func_impact_by_pred: Dict[str, int] = defaultdict(int)
    details: List[Dict[str, Any]] = []
    seen_superseded: Set[str] = set()

    # Group active non-negated relations by (subject_id, canonical_predicate).
    by_subj_pred: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for rel in active_relations:
        if rel.get("negated"):
            continue
        cp = canon(rel["predicate"])
        if cp in func_set:
            by_subj_pred[(rel["from_id"], cp)].append(rel)

    func_total = 0
    for (_subj_id, cp), rels in by_subj_pred.items():
        distinct_objs = {r["to_id"] for r in rels}
        if len(distinct_objs) <= 1:
            continue
        ordered = sorted(rels, key=_relation_chronology_key)
        winner = ordered[-1]
        for older in ordered[:-1]:
            if older["to_id"] == winner["to_id"]:
                continue
            if older["id"] not in seen_superseded:
                seen_superseded.add(older["id"])
                func_total += 1
                func_impact_by_pred[cp] += 1
                details.append({
                    "rule_kind": "functional_predicate",
                    "predicate": cp,
                    "superseded_edge_id": older["id"],
                    "winner_edge_id": winner["id"],
                    "subject": older["from_name"],
                    "old_object": older["to_name"],
                    "new_object": winner["to_name"],
                })

    # Exclusive groups: group active non-negated relations by (subject_id, object_id).
    excl_impact_by_group: Dict[Tuple[str, ...], int] = defaultdict(int)
    excl_total = 0
    by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for rel in active_relations:
        if rel.get("negated"):
            continue
        by_pair[(rel["from_id"], rel["to_id"])].append(rel)

    for grp in exclusive_groups:
        norm_grp = tuple(sorted({canon(p) for p in grp if p}))
        if len(norm_grp) < 2:
            continue
        grp_set = set(norm_grp)
        for _pair, rels in by_pair.items():
            in_grp = [r for r in rels if canon(r["predicate"]) in grp_set]
            preds_present = {canon(r["predicate"]) for r in in_grp}
            if len(preds_present) < 2:
                continue
            ordered = sorted(in_grp, key=_relation_chronology_key)
            winner = ordered[-1]
            win_pred = canon(winner["predicate"])
            for older in ordered[:-1]:
                if canon(older["predicate"]) == win_pred:
                    continue
                if older["id"] not in seen_superseded:
                    seen_superseded.add(older["id"])
                    excl_total += 1
                    excl_impact_by_group[norm_grp] += 1
                    details.append({
                        "rule_kind": "exclusive_group",
                        "group": list(norm_grp),
                        "superseded_edge_id": older["id"],
                        "winner_edge_id": winner["id"],
                        "subject": older["from_name"],
                        "object": older["to_name"],
                        "old_predicate": older["predicate"],
                        "new_predicate": winner["predicate"],
                    })

    preview = ReconciliationPreview(
        functional_edges_to_supersede=func_total,
        exclusive_edges_to_supersede=excl_total,
        details=details[:50],
    )
    return preview, dict(func_impact_by_pred), dict(excl_impact_by_group)


def _ancestor_closure(
    concepts_by_id: Dict[str, Concept],
    hierarchy_edges: Sequence[Any],
) -> Dict[str, Set[str]]:
    """Map each concept_id -> set of itself plus all ancestor concept IDs along concept_hierarchy."""
    parents_of: Dict[str, List[str]] = defaultdict(list)
    for e in hierarchy_edges:
        fid, tid = str(e.from_id), str(e.to_id)
        if fid in concepts_by_id and tid in concepts_by_id:
            parents_of[fid].append(tid)

    closure: Dict[str, Set[str]] = {}
    for cid in concepts_by_id:
        seen: Set[str] = {cid}
        stack = [cid]
        while stack:
            cur = stack.pop()
            for par in parents_of.get(cur, []):
                if par not in seen:
                    seen.add(par)
                    stack.append(par)
        closure[cid] = seen
    return closure


# ------------------------------------------------------ OntologyDiscoverer


class OntologyDiscoverer:
    """Hybrid graph-statistics + LLM semantic ontology discovery engine."""

    def __init__(self, store: RAGGraphStore, llm: LLMService, config: RAGConfig):
        self.store = store
        self.llm = llm
        self.config = config

    async def discover(self, space: Optional[str] = None) -> OntologyProposal:
        target_space = self.store.resolve_concept_space(space)
        spec = await self.store.get_ontology_spec(space=space)
        view = await self.store.get_ontology_graph_view(space=space)
        signals = self._compute_graph_signals(view)

        pred_res = await self._discover_predicate_rules(view, signals, spec)
        tax_res = await self._discover_taxonomy_evolution(view, signals)
        slot_res = await self._discover_slots(view, signals)

        # Build canonical predicate vocabulary from observed + promoted predicates.
        vocab = sorted(
            {
                normalise_predicate(r["predicate"])
                for r in view["active_relations"]
                if r.get("predicate")
            }
            | set(spec.predicate_vocabulary)
        )

        # Enrich proposals with exact dry-run reconciliation impact counts.
        merged_aliases = dict(spec.predicate_aliases)
        for ap in pred_res.predicate_aliases:
            if ap.alias and ap.canonical:
                merged_aliases[normalise_predicate(ap.alias)] = normalise_predicate(ap.canonical)

        preview, func_impacts, excl_impacts = _compute_reconciliation_preview(
            view["active_relations"],
            [fp.predicate for fp in pred_res.functional_predicates],
            [eg.predicates for eg in pred_res.exclusive_groups],
            merged_aliases,
        )

        enriched_funcs: List[FunctionalPredicateProposal] = []
        pred_stats = signals["predicate_stats"]
        for fp in pred_res.functional_predicates:
            np = normalise_predicate(fp.predicate)
            st = pred_stats.get(np, {})
            enriched_funcs.append(
                fp.model_copy(
                    update={
                        "predicate": np,
                        "support_count": max(fp.support_count, int(st.get("count", 0))),
                        "fanout_ratio": float(st.get("single_object_ratio", fp.fanout_ratio)),
                        "reconciliation_impact_count": int(func_impacts.get(np, 0)),
                        "risk_tier": "high",
                    }
                )
            )

        enriched_excl: List[ExclusiveGroupProposal] = []
        for eg in pred_res.exclusive_groups:
            norm_preds = sorted({normalise_predicate(p) for p in eg.predicates if p})
            if len(norm_preds) < 2:
                continue
            enriched_excl.append(
                eg.model_copy(
                    update={
                        "predicates": norm_preds,
                        "reconciliation_impact_count": int(excl_impacts.get(tuple(norm_preds), 0)),
                        "risk_tier": "high",
                    }
                )
            )

        enriched_aliases = [
            ap.model_copy(
                update={
                    "alias": normalise_predicate(ap.alias),
                    "canonical": normalise_predicate(ap.canonical),
                    "risk_tier": "high",
                }
            )
            for ap in pred_res.predicate_aliases
            if ap.alias and ap.canonical and normalise_predicate(ap.alias) != normalise_predicate(ap.canonical)
        ]

        enriched_sigs = [
            sp.model_copy(
                update={
                    "signature": sp.signature.model_copy(
                        update={"predicate": normalise_predicate(sp.signature.predicate)}
                    ),
                    "risk_tier": "low",
                }
            )
            for sp in pred_res.predicate_signatures
            if sp.signature.predicate
        ]

        # Enforce locked=True safety on concept merges at proposal time.
        concepts_by_name = {c.name.lower(): c for c in view["concepts_by_id"].values()}
        safe_merges: List[ConceptMergeProposal] = []
        for mp in tax_res.concept_merges:
            src = concepts_by_name.get(mp.source_concept.strip().lower())
            tgt = concepts_by_name.get(mp.target_concept.strip().lower())
            if src is None or tgt is None or src.id == tgt.id:
                continue
            if src.locked and not tgt.locked:
                # Flip direction so the locked concept is always the merge winner.
                mp = mp.model_copy(
                    update={"source_concept": tgt.name, "target_concept": src.name}
                )
            elif src.locked and tgt.locked:
                continue
            safe_merges.append(mp.model_copy(update={"risk_tier": "medium"}))

        safe_splits = [
            sp.model_copy(update={"risk_tier": "medium"})
            for sp in tax_res.concept_splits
            if len(sp.subconcepts) >= 2 and sp.concept_name.strip().lower() in concepts_by_name
        ]
        safe_disjoint = [
            dp.model_copy(update={"risk_tier": "low"})
            for dp in tax_res.disjointness
            if dp.concept_a.strip().lower() in concepts_by_name
            and dp.concept_b.strip().lower() in concepts_by_name
            and dp.concept_a.strip().lower() != dp.concept_b.strip().lower()
        ]
        safe_slots = [
            sp.model_copy(update={"risk_tier": "low"})
            for sp in slot_res.slots
            if sp.concept_name.strip().lower() in concepts_by_name and sp.slot.name.strip()
        ]

        return OntologyProposal(
            space=target_space,
            concept_scope=self.config.concept_scope,
            generated_at=_utc_now(),
            base_version=spec.version,
            functional_predicates=enriched_funcs,
            predicate_aliases=enriched_aliases,
            exclusive_groups=enriched_excl,
            predicate_signatures=enriched_sigs,
            predicate_vocabulary=vocab,
            concept_merges=safe_merges,
            concept_splits=safe_splits,
            disjointness=safe_disjoint,
            slots=safe_slots,
            reconciliation_preview=preview,
            stats={
                "active_entities": len(view["entities_by_id"]),
                "active_relations": len(view["active_relations"]),
                "active_concepts": len(view["concepts_by_id"]),
                "distinct_predicates": len(signals["predicate_stats"]),
                "merge_candidates_detected": len(signals["merge_candidates"]),
                "split_candidates_detected": len(signals["split_candidates"]),
            },
        )

    def _compute_graph_signals(self, view: Dict[str, Any]) -> Dict[str, Any]:
        entities_by_id = view["entities_by_id"]
        active_relations = view["active_relations"]
        all_relations = view["all_relations"]
        concepts_by_id = view["concepts_by_id"]
        concept_embeddings = view["concept_embeddings"]
        entity_to_concepts = view["entity_to_concepts"]
        concept_to_entities = view["concept_to_entities"]
        concept_to_relations = view["concept_to_relations"]

        # 1. Predicate statistics: fan-out, temporal replacements, domain/range concepts.
        pred_subjects: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
        pred_all_count: Counter = Counter()
        pred_superseded_count: Counter = Counter()
        pred_samples: Dict[str, List[str]] = defaultdict(list)
        pred_dom_range: Dict[str, Counter] = defaultdict(Counter)

        for rel in all_relations:
            np = normalise_predicate(rel["predicate"])
            pred_all_count[np] += 1
            if rel.get("superseded_by"):
                pred_superseded_count[np] += 1

        for rel in active_relations:
            np = normalise_predicate(rel["predicate"])
            pred_subjects[np][rel["from_id"]].add(rel["to_id"])
            if len(pred_samples[np]) < 5:
                neg = "NOT " if rel.get("negated") else ""
                pred_samples[np].append(
                    f"({rel['from_name']}) --[{neg}{np}]--> ({rel['to_name']})"
                )
            src_cids = entity_to_concepts.get(rel["from_id"], set())
            tgt_cids = entity_to_concepts.get(rel["to_id"], set())
            src_names = [concepts_by_id[c].name for c in src_cids if c in concepts_by_id] or ["*"]
            tgt_names = [concepts_by_id[c].name for c in tgt_cids if c in concepts_by_id] or ["*"]
            for sn in src_names:
                for tn in tgt_names:
                    if sn != "*" or tn != "*":
                        pred_dom_range[np][(sn, tn)] += 1

        predicate_stats: Dict[str, Dict[str, Any]] = {}
        for np, subj_map in pred_subjects.items():
            n_subj = len(subj_map)
            single_subj = sum(1 for objs in subj_map.values() if len(objs) == 1)
            top_dr = [
                {"domain": d, "range": r, "count": cnt}
                for (d, r), cnt in pred_dom_range[np].most_common(3)
            ]
            predicate_stats[np] = {
                "predicate": np,
                "count": pred_all_count[np],
                "active_subjects": n_subj,
                "single_object_ratio": round(single_subj / float(max(1, n_subj)), 4),
                "superseded_count": pred_superseded_count[np],
                "top_domain_range": top_dr,
                "samples": pred_samples[np],
            }

        # 2. Concept merge candidates (Jaccard overlap on grounded items + embedding cosine).
        cids = sorted(concepts_by_id.keys())
        merge_candidates: List[Dict[str, Any]] = []
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                ca_id, cb_id = cids[i], cids[j]
                items_a = concept_to_entities.get(ca_id, set()) | concept_to_relations.get(ca_id, set())
                items_b = concept_to_entities.get(cb_id, set()) | concept_to_relations.get(cb_id, set())
                union = items_a | items_b
                jaccard = len(items_a & items_b) / float(len(union)) if union else 0.0
                cos = cosine_similarity(
                    concept_embeddings.get(ca_id, []), concept_embeddings.get(cb_id, [])
                )
                if jaccard >= self.config.ontology_merge_overlap_threshold or cos >= self.config.concept_dedup_threshold:
                    merge_candidates.append({
                        "concept_a": concepts_by_id[ca_id].name,
                        "concept_a_locked": concepts_by_id[ca_id].locked,
                        "concept_b": concepts_by_id[cb_id].name,
                        "concept_b_locked": concepts_by_id[cb_id].locked,
                        "jaccard_overlap": round(jaccard, 4),
                        "cosine_similarity": round(cos, 4),
                        "shared_items": len(items_a & items_b),
                    })

        # 3. Concept split candidates (large concepts whose grounded entities form 2+ distinct clusters).
        split_candidates: List[Dict[str, Any]] = []
        for cid, eids in concept_to_entities.items():
            if len(eids) < self.config.ontology_split_min_items:
                continue
            ent_items = [entities_by_id[eid] for eid in sorted(eids) if eid in entities_by_id]
            subclusters = cluster_by_embedding(
                ent_items, threshold=self.config.concept_cluster_threshold, max_cluster_size=12
            )
            meaningful = [cl for cl in subclusters if len(cl) >= 2]
            if len(meaningful) >= 2:
                split_candidates.append({
                    "concept_name": concepts_by_id[cid].name,
                    "total_entities": len(ent_items),
                    "clusters": [
                        {
                            "entity_ids": [it["id"] for it in cl],
                            "entity_names": [it["name"] for it in cl[:8]],
                        }
                        for cl in meaningful[:4]
                    ],
                })

        # 4. Concept slot signals (recurring outbound predicates across grounded entities).
        rels_by_subj: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rel in active_relations:
            if not rel.get("negated"):
                rels_by_subj[rel["from_id"]].append(rel)

        slot_signals: Dict[str, List[Dict[str, Any]]] = {}
        for cid, eids in concept_to_entities.items():
            if not eids:
                continue
            cname = concepts_by_id[cid].name
            pred_ent_hits: Dict[str, Set[str]] = defaultdict(set)
            pred_edge_cnt: Counter = Counter()
            pred_range_cnt: Dict[str, Counter] = defaultdict(Counter)
            for eid in eids:
                for rel in rels_by_subj.get(eid, []):
                    np = normalise_predicate(rel["predicate"])
                    pred_ent_hits[np].add(eid)
                    pred_edge_cnt[np] += 1
                    for tcid in entity_to_concepts.get(rel["to_id"], set()):
                        if tcid in concepts_by_id:
                            pred_range_cnt[np][concepts_by_id[tcid].name] += 1
            rows = []
            for np, hit_eids in pred_ent_hits.items():
                fill_rate = len(hit_eids) / float(len(eids))
                avg_per_ent = pred_edge_cnt[np] / float(max(1, len(hit_eids)))
                top_range = (
                    pred_range_cnt[np].most_common(1)[0][0]
                    if pred_range_cnt[np]
                    else None
                )
                rows.append({
                    "predicate": np,
                    "fill_rate": round(fill_rate, 4),
                    "support_entities": len(hit_eids),
                    "total_entities": len(eids),
                    "cardinality": "single" if avg_per_ent <= 1.05 else "many",
                    "dominant_range_concept": top_range,
                })
            rows.sort(key=lambda r: (-r["fill_rate"], -r["support_entities"], r["predicate"]))
            if rows:
                slot_signals[cname] = rows[:12]

        return {
            "predicate_stats": predicate_stats,
            "merge_candidates": merge_candidates,
            "split_candidates": split_candidates,
            "slot_signals": slot_signals,
        }

    async def _discover_predicate_rules(
        self,
        view: Dict[str, Any],
        signals: Dict[str, Any],
        spec: OntologySpec,
    ) -> _LLMPredicateDiscoveryResponse:
        pred_stats = signals["predicate_stats"]
        if not pred_stats:
            return _LLMPredicateDiscoveryResponse()

        concept_names = sorted(c.name for c in view["concepts_by_id"].values())
        stat_lines = []
        for np, st in sorted(pred_stats.items(), key=lambda kv: -kv[1]["count"])[:60]:
            dr_str = ", ".join(
                f"{d['domain']}->{d['range']} ({d['count']})" for d in st["top_domain_range"]
            )
            stat_lines.append(
                f"- {np}: count={st['count']}, active_subjects={st['active_subjects']}, "
                f"single_obj_ratio={st['single_object_ratio']}, superseded={st['superseded_count']}, "
                f"domain_range=[{dr_str}], samples={st['samples'][:3]}"
            )

        user_prompt = (
            f"Already Promoted Functional Predicates: {spec.functional_predicates}\n"
            f"Already Promoted Aliases: {spec.predicate_aliases}\n"
            f"Already Promoted Exclusive Groups: {spec.exclusive_predicate_groups}\n"
            f"Active Concepts: {concept_names[:50]}\n\n"
            "Observed Predicate Statistics:\n" + "\n".join(stat_lines)
        )
        try:
            raw = await self.llm.chat_completion(
                [
                    {"role": "system", "content": PREDICATE_DISCOVERY_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=_LLMPredicateDiscoveryResponse,
                role="concept",
            )
        except Exception as e:
            logger.warning("Predicate ontology discovery LLM call failed (%s).", str(e)[:160])
            return _LLMPredicateDiscoveryResponse()

        return _parse_structured(raw, _LLMPredicateDiscoveryResponse) or _LLMPredicateDiscoveryResponse()

    async def _discover_taxonomy_evolution(
        self,
        view: Dict[str, Any],
        signals: Dict[str, Any],
    ) -> _LLMTaxonomyDiscoveryResponse:
        concepts = list(view["concepts_by_id"].values())
        if len(concepts) < 2 and not signals["split_candidates"]:
            return _LLMTaxonomyDiscoveryResponse()

        concept_lines = [
            f"- {c.name} (kind={c.kind}, locked={c.locked}, entities={len(view['concept_to_entities'].get(c.id or '', set()))}, "
            f"aliases={c.aliases}): {c.definition}"[:340]
            for c in sorted(concepts, key=lambda x: x.name.lower())[:50]
        ]
        merge_lines = [
            f"- {m['concept_a']} (locked={m['concept_a_locked']}) <-> {m['concept_b']} "
            f"(locked={m['concept_b_locked']}): jaccard={m['jaccard_overlap']}, cosine={m['cosine_similarity']}, "
            f"shared={m['shared_items']}"
            for m in signals["merge_candidates"][:20]
        ]
        split_lines = [
            f"- {s['concept_name']} ({s['total_entities']} entities): clusters={s['clusters']}"
            for s in signals["split_candidates"][:10]
        ]
        user_prompt = (
            "Active Concepts:\n" + "\n".join(concept_lines)
            + "\n\nStatistical Merge Candidates:\n" + ("\n".join(merge_lines) if merge_lines else "None")
            + "\n\nStatistical Split Candidates:\n" + ("\n".join(split_lines) if split_lines else "None")
        )
        try:
            raw = await self.llm.chat_completion(
                [
                    {"role": "system", "content": TAXONOMY_DISCOVERY_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=_LLMTaxonomyDiscoveryResponse,
                role="concept",
            )
        except Exception as e:
            logger.warning("Taxonomy ontology discovery LLM call failed (%s).", str(e)[:160])
            return _LLMTaxonomyDiscoveryResponse()

        return _parse_structured(raw, _LLMTaxonomyDiscoveryResponse) or _LLMTaxonomyDiscoveryResponse()

    async def _discover_slots(
        self,
        view: Dict[str, Any],
        signals: Dict[str, Any],
    ) -> _LLMSlotDiscoveryResponse:
        concepts = list(view["concepts_by_id"].values())
        if not concepts:
            return _LLMSlotDiscoveryResponse()

        lines = []
        for c in sorted(concepts, key=lambda x: x.name.lower())[:40]:
            ex_slots = [f"{s.name}({s.predicates}, required={s.required})" for s in c.slots]
            sig_rows = signals["slot_signals"].get(c.name, [])
            sig_str = "; ".join(
                f"{r['predicate']} (fill={r['fill_rate']}, card={r['cardinality']}, range={r['dominant_range_concept']})"
                for r in sig_rows[:8]
            )
            lines.append(
                f"- Concept '{c.name}' (kind={c.kind}): {c.definition} | existing_slots={ex_slots} | "
                f"observed_predicates=[{sig_str}]"
            )

        user_prompt = "Concepts and Observed Instance Predicates:\n" + "\n".join(lines)
        try:
            raw = await self.llm.chat_completion(
                [
                    {"role": "system", "content": SLOT_DISCOVERY_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=_LLMSlotDiscoveryResponse,
                role="concept",
            )
        except Exception as e:
            logger.warning("Slot ontology discovery LLM call failed (%s).", str(e)[:160])
            return _LLMSlotDiscoveryResponse()

        return _parse_structured(raw, _LLMSlotDiscoveryResponse) or _LLMSlotDiscoveryResponse()


# --------------------------------------------------------- OntologyApplier


class OntologyApplier:
    """Applies approved proposals from an :class:`OntologyProposal` to PostgreSQL via post-graph."""

    def __init__(self, store: RAGGraphStore, llm: LLMService, config: RAGConfig):
        self.store = store
        self.llm = llm
        self.config = config

    async def apply(
        self,
        proposal: OntologyProposal,
        *,
        min_confidence: Optional[float] = None,
        allowed_risk_tiers: Optional[Sequence[str]] = None,
        reconcile_existing: bool = False,
        space: Optional[str] = None,
    ) -> Dict[str, Any]:
        eff_conf = (
            float(min_confidence)
            if min_confidence is not None
            else float(self.config.ontology_min_confidence)
        )
        tiers = {t.lower() for t in (allowed_risk_tiers or _RISK_TIERS_ALL)}

        def _admit(item: Any) -> bool:
            return (
                bool(getattr(item, "approved", True))
                and float(getattr(item, "confidence", 1.0)) >= eff_conf
                and str(getattr(item, "risk_tier", "low")).lower() in tiers
            )

        spec = await self.store.get_ontology_spec(space=space)

        # 1. Low-risk additive updates: slots, disjointness, signatures, vocabulary.
        slots_applied = 0
        for sp in proposal.slots:
            if not _admit(sp):
                continue
            cv = await self.store.resolve_concept(sp.concept_name, space=space, include_dormant=False)
            if cv is None:
                continue
            slot_obj = sp.slot.model_copy(
                update={
                    "predicates": [normalise_predicate(p) for p in sp.slot.predicates if p],
                    "origin": sp.slot.origin or "induced",
                }
            )
            await self.store.add_concept_slot(str(cv.id), slot_obj)
            slots_applied += 1

        disjoint_applied = 0
        disjoint_pairs_list: List[List[str]] = [
            sorted(str(x).strip() for x in pair)
            for pair in (spec.disjoint_with or ())
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        ]
        disjoint_pair_keys = {(p[0].lower(), p[1].lower()) for p in disjoint_pairs_list}
        for dp in proposal.disjointness:
            if not _admit(dp):
                continue
            va = await self.store.resolve_concept(dp.concept_a, space=space, include_dormant=False)
            vb = await self.store.resolve_concept(dp.concept_b, space=space, include_dormant=False)
            if va is None or vb is None or str(va.id) == str(vb.id):
                continue
            await self.store.link_concept_association(
                str(va.id),
                str(vb.id),
                "disjoint_with",
                confidence=dp.confidence,
                rationale=dp.rationale or f"{dp.concept_a} and {dp.concept_b} are disjoint.",
                origin="induced",
                space=space,
            )
            name_a = str((va.payload or {}).get("name") or dp.concept_a).strip()
            name_b = str((vb.payload or {}).get("name") or dp.concept_b).strip()
            pair_sorted = sorted([name_a, name_b])
            pair_key = (pair_sorted[0].lower(), pair_sorted[1].lower())
            if pair_key not in disjoint_pair_keys:
                disjoint_pair_keys.add(pair_key)
                disjoint_pairs_list.append(pair_sorted)
            disjoint_applied += 1

        signatures = dict(spec.predicate_signatures)
        signatures_applied = 0
        for sig_prop in proposal.predicate_signatures:
            if not _admit(sig_prop):
                continue
            np = normalise_predicate(sig_prop.signature.predicate)
            if not np:
                continue
            signatures[np] = sig_prop.signature.model_copy(update={"predicate": np})
            signatures_applied += 1

        vocab = list(
            dict.fromkeys(
                list(spec.predicate_vocabulary)
                + [normalise_predicate(p) for p in proposal.predicate_vocabulary if p]
            )
        )

        # 2. Medium-risk taxonomy evolution: concept merges and splits.
        merges_applied = 0
        for mp in proposal.concept_merges:
            if not _admit(mp):
                continue
            src_v = await self.store.resolve_concept(mp.source_concept, space=space, include_dormant=True)
            tgt_v = await self.store.resolve_concept(mp.target_concept, space=space, include_dormant=True)
            if src_v is None or tgt_v is None or str(src_v.id) == str(tgt_v.id):
                continue
            try:
                await self.store.merge_concepts(str(src_v.id), str(tgt_v.id), space=space)
                merges_applied += 1
            except ValueError as e:
                logger.warning("Skipped concept merge %s -> %s: %s", mp.source_concept, mp.target_concept, e)

        splits_applied = 0
        for sp in proposal.concept_splits:
            if not _admit(sp) or len(sp.subconcepts) < 2:
                continue
            parent_v = await self.store.resolve_concept(sp.concept_name, space=space, include_dormant=False)
            if parent_v is None:
                continue
            created_children = 0
            for sub in sp.subconcepts:
                if not sub.name.strip():
                    continue
                child_c = Concept(
                    name=sub.name.strip(),
                    kind=self.store.vertex_to_concept(parent_v).kind,
                    definition=sub.definition,
                    scope_in=sub.scope_in,
                    scope_out=sub.scope_out,
                    origin="induced",
                    locked=False,
                    dirty=True,
                )
                emb = await self.llm.get_embedding(concept_embed_text(child_c))
                child_v = await self.store.upsert_concept(child_c, emb, space=space)
                rel = sub.relation_to_parent if sub.relation_to_parent in ("is_a", "part_of") else "is_a"
                try:
                    await self.store.link_concept_hierarchy(
                        str(child_v.id),
                        str(parent_v.id),
                        rel,
                        confidence=sp.confidence,
                        rationale=sp.rationale or f"Split from {sp.concept_name}",
                        origin="induced",
                        space=space,
                    )
                except CyclicReferenceError:
                    pass
                for eid in sub.member_entity_ids:
                    await self.store.ground_entity_to_concept(
                        str(eid), str(child_v.id), "instance_of", confidence=sp.confidence, origin="induced", space=space
                    )
                for rid in sub.member_relation_ids:
                    await self.store.ground_relation_to_concept(
                        str(rid), str(child_v.id), "supports", confidence=sp.confidence, origin="induced", space=space
                    )
                created_children += 1
            if created_children >= 2:
                await self.store.recompute_concept_depths(space=space)
                await self.store.refresh_concept_telemetry_and_dormancy(space=space)
                splits_applied += 1

        # 3. High-risk behavioral rules: functional predicates, aliases, exclusive groups.
        func_set = set(spec.functional_predicates)
        newly_promoted_funcs: List[str] = []
        for fp in proposal.functional_predicates:
            if not _admit(fp):
                continue
            np = normalise_predicate(fp.predicate)
            if np and np not in func_set:
                func_set.add(np)
                newly_promoted_funcs.append(np)

        aliases = dict(spec.predicate_aliases)
        aliases_applied = 0
        for ap in proposal.predicate_aliases:
            if not _admit(ap):
                continue
            a_norm = normalise_predicate(ap.alias)
            c_norm = normalise_predicate(ap.canonical)
            if a_norm and c_norm and a_norm != c_norm:
                aliases[a_norm] = c_norm
                aliases_applied += 1

        excl_groups: List[List[str]] = [sorted(set(g)) for g in spec.exclusive_predicate_groups if len(g) >= 2]
        excl_keys = {tuple(g) for g in excl_groups}
        newly_promoted_excl: List[List[str]] = []
        for eg in proposal.exclusive_groups:
            if not _admit(eg):
                continue
            norm_g = sorted({normalise_predicate(p) for p in eg.predicates if p})
            if len(norm_g) >= 2 and tuple(norm_g) not in excl_keys:
                excl_groups.append(norm_g)
                excl_keys.add(tuple(norm_g))
                newly_promoted_excl.append(norm_g)

        applied_record = {
            "applied_at": _utc_now(),
            "allowed_risk_tiers": sorted(tiers),
            "min_confidence": eff_conf,
            "reconcile_existing": bool(reconcile_existing),
            "functional_predicates_added": newly_promoted_funcs,
            "aliases_applied": aliases_applied,
            "exclusive_groups_added": newly_promoted_excl,
            "signatures_applied": signatures_applied,
            "slots_applied": slots_applied,
            "disjointness_applied": disjoint_applied,
            "merges_applied": merges_applied,
            "splits_applied": splits_applied,
        }

        updated_spec = OntologySpec(
            version=spec.version + 1,
            functional_predicates=sorted(func_set),
            predicate_aliases=aliases,
            exclusive_predicate_groups=excl_groups,
            predicate_vocabulary=vocab,
            predicate_signatures=signatures,
            disjoint_with=disjoint_pairs_list,
            applied_proposals=(list(spec.applied_proposals) + [applied_record])[-50:],
        )
        saved_spec = await self.store.save_ontology_spec(updated_spec, space=space)

        # 4. Optional retroactive reconciliation (never deletes edges; uses mark_superseded).
        reconciled_ids: List[str] = []
        if reconcile_existing and (newly_promoted_funcs or newly_promoted_excl):
            view = await self.store.get_ontology_graph_view(space=space)
            preview, _, _ = _compute_reconciliation_preview(
                view["active_relations"],
                newly_promoted_funcs,
                newly_promoted_excl,
                aliases,
            )
            by_winner: Dict[str, List[str]] = defaultdict(list)
            for det in preview.details:
                by_winner[str(det["winner_edge_id"])].append(str(det["superseded_edge_id"]))
            d_space = self.store.resolve_concept_data_space(space)
            for winner_id, older_ids in by_winner.items():
                closed = await self.store.mark_superseded(older_ids, winner_id, space=d_space)
                reconciled_ids.extend(closed)
            if reconciled_ids:
                await self.store.mark_concepts_dirty_for_items(
                    relation_ids=reconciled_ids, space=space, refresh_dormancy=True
                )

        return {
            "ontology_version": saved_spec.version,
            **applied_record,
            "reconciled_relations": len(reconciled_ids),
            "reconciled_relation_ids": reconciled_ids,
        }


# --------------------------------------------------------- OntologyAuditor


class OntologyAuditor:
    """Full structural + LLM semantic auditor for promoted ontologies."""

    def __init__(self, store: RAGGraphStore, llm: LLMService, config: RAGConfig):
        self.store = store
        self.llm = llm
        self.config = config

    async def audit(
        self,
        space: Optional[str] = None,
        *,
        include_llm_analysis: bool = True,
    ) -> OntologyAuditReport:
        target_space = self.store.resolve_concept_space(space)
        spec = await self.store.get_ontology_spec(space=space)
        view = await self.store.get_ontology_graph_view(space=space)

        entities_by_id = view["entities_by_id"]
        active_relations = view["active_relations"]
        concepts_by_id = view["concepts_by_id"]
        entity_to_concepts = view["entity_to_concepts"]
        concept_to_entities = view["concept_to_entities"]
        concept_to_relations = view["concept_to_relations"]
        hierarchy_edges = view["hierarchy_edges"]
        association_edges = view["association_edges"]

        ancestors = _ancestor_closure(concepts_by_id, hierarchy_edges)
        alias_map = {
            normalise_predicate(k): normalise_predicate(v)
            for k, v in spec.predicate_aliases.items()
            if k and v
        }

        def canon_pred(p: str) -> str:
            np = normalise_predicate(p)
            return alias_map.get(np, np)

        def entity_concept_names_with_ancestors(eid: str) -> Set[str]:
            names: Set[str] = set()
            for cid in entity_to_concepts.get(eid, set()):
                for anc_id in ancestors.get(cid, {cid}):
                    if anc_id in concepts_by_id:
                        names.add(concepts_by_id[anc_id].name.lower())
            return names

        rels_by_subj: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rel in active_relations:
            if not rel.get("negated"):
                rels_by_subj[rel["from_id"]].append(rel)

        # 1. Instance-level & concept-level slot gaps.
        slot_gaps: List[SlotGap] = []
        required_checks = 0
        required_filled = 0

        for cid, concept in concepts_by_id.items():
            if not concept.slots:
                continue
            grounded_eids = sorted(concept_to_entities.get(cid, set()))
            grounded_rids = concept_to_relations.get(cid, set())
            grounded_rel_preds = {
                canon_pred(r["predicate"])
                for r in active_relations
                if r["id"] in grounded_rids and not r.get("negated")
            }

            if not grounded_eids:
                # Concept-level gap check for required slots on concepts with no instances yet.
                for slot in concept.slots:
                    if not slot.required:
                        continue
                    required_checks += 1
                    slot_preds = {canon_pred(p) for p in slot.predicates if p}
                    if slot_preds and (slot_preds & grounded_rel_preds):
                        required_filled += 1
                    else:
                        slot_gaps.append(
                            SlotGap(
                                gap_kind="concept",
                                concept_name=concept.name,
                                slot_name=slot.name,
                                required=True,
                                expected_predicates=list(slot.predicates),
                                expected_range_concept=slot.expected_range_concept,
                                severity="high",
                            )
                        )
                continue

            for eid in grounded_eids:
                ent = entities_by_id[eid]
                out_rels = rels_by_subj.get(eid, [])
                for slot in concept.slots:
                    slot_preds = {canon_pred(p) for p in slot.predicates if p}
                    matched = False
                    for rel in out_rels:
                        if slot_preds and canon_pred(rel["predicate"]) not in slot_preds:
                            continue
                        if slot.expected_range_concept:
                            tgt_concepts = entity_concept_names_with_ancestors(rel["to_id"])
                            if tgt_concepts and slot.expected_range_concept.strip().lower() not in tgt_concepts:
                                continue
                        matched = True
                        break
                    if slot.required:
                        required_checks += 1
                        if matched:
                            required_filled += 1
                    if not matched:
                        slot_gaps.append(
                            SlotGap(
                                gap_kind="instance",
                                concept_name=concept.name,
                                slot_name=slot.name,
                                required=slot.required,
                                entity_id=eid,
                                entity_name=ent["name"],
                                expected_predicates=list(slot.predicates),
                                expected_range_concept=slot.expected_range_concept,
                                severity="high" if slot.required else "medium",
                            )
                        )

        # 2. Domain/range signature violations.
        sig_violations: List[SignatureViolation] = []
        sig_checked = 0
        sig_compliant = 0
        sigs_by_pred = {
            canon_pred(k): v for k, v in spec.predicate_signatures.items()
        }
        for rel in active_relations:
            cp = canon_pred(rel["predicate"])
            sig = sigs_by_pred.get(cp)
            if sig is None:
                continue
            subj_concepts = entity_concept_names_with_ancestors(rel["from_id"])
            obj_concepts = entity_concept_names_with_ancestors(rel["to_id"])
            checked_here = False
            reasons: List[str] = []
            if sig.domain_concept and subj_concepts:
                checked_here = True
                if sig.domain_concept.strip().lower() not in subj_concepts:
                    reasons.append(
                        f"subject '{rel['from_name']}' concepts {sorted(subj_concepts)} do not match domain '{sig.domain_concept}'"
                    )
            if sig.range_concept and obj_concepts:
                checked_here = True
                if sig.range_concept.strip().lower() not in obj_concepts:
                    reasons.append(
                        f"object '{rel['to_name']}' concepts {sorted(obj_concepts)} do not match range '{sig.range_concept}'"
                    )
            if checked_here:
                sig_checked += 1
                if not reasons:
                    sig_compliant += 1
                else:
                    sig_violations.append(
                        SignatureViolation(
                            relation_id=rel["id"],
                            subject_name=rel["from_name"],
                            predicate=rel["predicate"],
                            object_name=rel["to_name"],
                            expected_domain=sig.domain_concept,
                            actual_subject_concepts=sorted(subj_concepts),
                            expected_range=sig.range_concept,
                            actual_object_concepts=sorted(obj_concepts),
                            reason="; ".join(reasons),
                        )
                    )

        # 3. Disjointness violations.
        disjoint_pairs: List[Tuple[str, str, str]] = []
        for ae in association_edges:
            if ae.relation_type != "disjoint_with":
                continue
            fa, fb = str(ae.from_id), str(ae.to_id)
            if fa in concepts_by_id and fb in concepts_by_id:
                disjoint_pairs.append(
                    (fa, fb, str((ae.payload or {}).get("rationale") or ""))
                )

        disjoint_violations: List[DisjointnessViolation] = []
        for eid, ent in entities_by_id.items():
            direct_cids = entity_to_concepts.get(eid, set())
            if len(direct_cids) < 2 and not disjoint_pairs:
                continue
            all_cids: Set[str] = set()
            for cid in direct_cids:
                all_cids.update(ancestors.get(cid, {cid}))
            for ca_id, cb_id, rationale in disjoint_pairs:
                if ca_id in all_cids and cb_id in all_cids:
                    disjoint_violations.append(
                        DisjointnessViolation(
                            entity_id=eid,
                            entity_name=ent["name"],
                            concept_a=concepts_by_id[ca_id].name,
                            concept_b=concepts_by_id[cb_id].name,
                            rationale=rationale,
                        )
                    )

        # 4. Coverage summary.
        total_ents = len(entities_by_id)
        grounded_ents = sum(1 for eid in entities_by_id if entity_to_concepts.get(eid))
        ent_rate = round(grounded_ents / float(total_ents), 4) if total_ents else 1.0
        sig_rate = round(sig_compliant / float(sig_checked), 4) if sig_checked else 1.0
        slot_rate = round(required_filled / float(required_checks), 4) if required_checks else 1.0
        disjoint_penalty = min(0.25, 0.05 * len(disjoint_violations))
        completeness = round(
            max(0.0, (ent_rate * 0.35 + sig_rate * 0.30 + slot_rate * 0.35) - disjoint_penalty),
            4,
        )

        coverage = OntologyCoverageSummary(
            total_active_entities=total_ents,
            grounded_entities=grounded_ents,
            entity_grounding_rate=ent_rate,
            total_active_relations=len(active_relations),
            signature_checked_relations=sig_checked,
            signature_compliant_relations=sig_compliant,
            signature_compliance_rate=sig_rate,
            required_slot_checks=required_checks,
            required_slot_filled=required_filled,
            required_slot_fill_rate=slot_rate,
            completeness_score=completeness,
        )

        # 5. Full LLM semantic audit pass (when enabled).
        llm_findings: List[AuditFinding] = []
        fp_notes: List[str] = []
        follow_ups: List[str] = []
        llm_analyzed = False

        if include_llm_analysis and (
            slot_gaps or sig_violations or disjoint_violations or active_relations
        ):
            llm_res = await self._run_llm_audit(
                spec=spec,
                concepts=list(concepts_by_id.values()),
                slot_gaps=slot_gaps,
                sig_violations=sig_violations,
                disjoint_violations=disjoint_violations,
                coverage=coverage,
                sample_relations=active_relations[:30],
            )
            if llm_res is not None:
                llm_analyzed = True
                llm_findings = llm_res.findings
                fp_notes = llm_res.false_positive_notes
                follow_ups = list(
                    dict.fromkeys(
                        list(llm_res.follow_up_questions)
                        + [f.follow_up_question for f in llm_res.findings if f.follow_up_question]
                    )
                )

        return OntologyAuditReport(
            space=target_space,
            concept_scope=self.config.concept_scope,
            ontology_version=spec.version,
            audited_at=_utc_now(),
            slot_gaps=slot_gaps,
            signature_violations=sig_violations,
            disjointness_violations=disjoint_violations,
            coverage=coverage,
            llm_findings=llm_findings,
            llm_false_positive_notes=fp_notes,
            follow_up_questions=follow_ups,
            llm_analyzed=llm_analyzed,
        )

    async def _run_llm_audit(
        self,
        *,
        spec: OntologySpec,
        concepts: Sequence[Concept],
        slot_gaps: Sequence[SlotGap],
        sig_violations: Sequence[SignatureViolation],
        disjoint_violations: Sequence[DisjointnessViolation],
        coverage: OntologyCoverageSummary,
        sample_relations: Sequence[Dict[str, Any]],
    ) -> Optional[_LLMAuditResponse]:
        prompt_parts = [
            f"Ontology Version: {spec.version}",
            f"Coverage Summary: {coverage.model_dump()}",
            f"Promoted Functional Predicates: {spec.functional_predicates}",
            f"Promoted Signatures: {list(spec.predicate_signatures.keys())}",
            "\nConcepts & Slots:",
        ]
        for c in concepts[:30]:
            prompt_parts.append(
                f"- {c.name}: slots={[s.model_dump() for s in c.slots]}"
            )
        prompt_parts.append("\nStructural Slot Gaps:")
        for g in slot_gaps[:30]:
            prompt_parts.append(f"- {g.model_dump()}")
        if not slot_gaps:
            prompt_parts.append("- None")

        prompt_parts.append("\nSignature Violations:")
        for sv in sig_violations[:20]:
            prompt_parts.append(f"- {sv.model_dump()}")
        if not sig_violations:
            prompt_parts.append("- None")

        prompt_parts.append("\nDisjointness Violations:")
        for dv in disjoint_violations[:20]:
            prompt_parts.append(f"- {dv.model_dump()}")
        if not disjoint_violations:
            prompt_parts.append("- None")

        prompt_parts.append("\nSample Active Relations:")
        for rel in sample_relations:
            neg = "NOT " if rel.get("negated") else ""
            prompt_parts.append(
                f"- [rel:{rel['id']}] ({rel['from_name']}) --[{neg}{rel['predicate']}]--> ({rel['to_name']}): {rel.get('description', '')}"[:300]
            )

        try:
            raw = await self.llm.chat_completion(
                [
                    {"role": "system", "content": AUDIT_ANALYSIS_PROMPT},
                    {"role": "user", "content": "\n".join(prompt_parts)},
                ],
                response_format=_LLMAuditResponse,
                role="concept",
            )
        except Exception as e:
            logger.warning("LLM ontology audit pass failed (%s); returning structural audit only.", str(e)[:160])
            return None
        return _parse_structured(raw, _LLMAuditResponse)
