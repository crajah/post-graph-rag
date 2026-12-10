"""Concept-DAG DomainTransferGraph builder and domain-trust helpers for post-graph-rag.

Constructs a standalone ``post_graph.DomainTransferGraph`` purely from stored
Concepts, ``concept_hierarchy`` (``is_a``, ``part_of``), ``concept_associations``
(``relates_to``, ``overlaps_with``, ``depends_on``, ``disjoint_with``), active
``OntologySpec.disjoint_with``, and concept embeddings, strictly via
``post-graph`` abstractions.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Dict, Mapping, Optional, Sequence, Set, Tuple

from post_graph import (
    DEFAULT_EMBEDDING_THRESHOLD,
    DEFAULT_ENDORSEMENT_PREDICATES,
    DEFAULT_HIERARCHY_DECAY,
    DEFAULT_INTEGRITY_CHANNEL,
    DEFAULT_MAX_HIERARCHY_DEPTH,
    VALID_DOMAIN_STAKES,
    VALID_HIERARCHY_RELATIONS,
    DomainAffinityResult,
    DomainTransferGraph,
    DomainTrustReading,
    Edge,
    MultihopContribution,
    Vertex,
    apply_empirical_damping_on_miss,
    evaluate_domain_trust,
    extract_domain_credit_readings,
    normalize_domain_name,
)
from post_graph.signals import evaluate_signal_channel, utc_now

from post_graph_rag.models import OntologySpec

#: Default lateral overlap weights mapped from Concept association predicates.
DEFAULT_OVERLAPS_WITH_WEIGHT: float = 0.70
DEFAULT_RELATES_TO_WEIGHT: float = 0.50
DEFAULT_DEPENDS_ON_WEIGHT: float = 0.35


def _clamp_unit(value: Any, default: float) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return max(0.0, min(1.0, v))


def build_domain_transfer_graph_from_records(
    concepts: Sequence[Vertex],
    hierarchy_edges: Sequence[Edge],
    association_edges: Sequence[Edge],
    *,
    ontology_spec: Optional[OntologySpec] = None,
    domain_stakes: Optional[Mapping[str, str]] = None,
    embedding_threshold: float = DEFAULT_EMBEDDING_THRESHOLD,
    hierarchy_decay: float = DEFAULT_HIERARCHY_DECAY,
    overlaps_with_weight: float = DEFAULT_OVERLAPS_WITH_WEIGHT,
    relates_to_weight: float = DEFAULT_RELATES_TO_WEIGHT,
    depends_on_weight: float = DEFAULT_DEPENDS_ON_WEIGHT,
    base_graph: Optional[DomainTransferGraph] = None,
) -> DomainTransferGraph:
    """Build a ``DomainTransferGraph`` from Concept vertices, DAG edges, and OntologySpec.

    Precedence for domain relationships:
    - Hard ``disjoint_with`` (from both ``concept_associations`` and
      ``OntologySpec.disjoint_with``) always blocks transfer and propagates
      downward automatically across ``is_a`` / ``part_of`` descendants.
    - Explicit lateral associations (``overlaps_with``, ``relates_to``,
      ``depends_on``) map into explicit overlap weights (honoring payload
      ``weight`` or ``affinity`` when present, otherwise ``confidence * default``).
    - Concept embeddings populate conservative thresholded cosine fallback.
    - Caller-provided *domain_stakes* and *base_graph* rules are applied on top.
    """
    dtg = (
        DomainTransferGraph.from_dict(base_graph.to_dict())
        if base_graph is not None
        else DomainTransferGraph(
            embedding_threshold=embedding_threshold,
            hierarchy_decay=hierarchy_decay,
        )
    )

    id_to_name: Dict[str, str] = {}
    for v in concepts:
        payload = v.payload if isinstance(v.payload, dict) else {}
        if payload.get("dormant_since"):
            continue
        raw_name = str(payload.get("name") or "").strip()
        if not raw_name:
            continue
        canon = normalize_domain_name(raw_name)
        id_to_name[str(v.id)] = canon

        for alias in payload.get("aliases") or ():
            if isinstance(alias, str) and alias.strip():
                dtg.add_alias(alias, canon)

        emb = getattr(v, "embedding", None)
        if emb:
            dtg.set_embedding(canon, emb)

        raw_stakes = payload.get("stakes") or payload.get("domain_stakes")
        if isinstance(raw_stakes, str) and raw_stakes.strip().lower() in VALID_DOMAIN_STAKES:
            dtg.set_stakes(canon, raw_stakes)

    # 1. Hierarchy edges (child -> parent: is_a, part_of).
    for h_edge in hierarchy_edges:
        payload = h_edge.payload if isinstance(h_edge.payload, dict) else {}
        if payload.get("dormant_since") or payload.get("superseded_by"):
            continue
        rel = str(h_edge.relation_type or "").strip().lower()
        if rel not in VALID_HIERARCHY_RELATIONS:
            continue
        child_name = id_to_name.get(str(h_edge.from_id))
        parent_name = id_to_name.get(str(h_edge.to_id))
        if not child_name or not parent_name or child_name == parent_name:
            continue
        conf = _clamp_unit(payload.get("confidence"), 1.0)
        if conf > 0.0:
            dtg.add_parent(child_name, parent_name, relation_type=rel, weight=conf)

    # 2. Lateral concept associations (disjoint_with, overlaps_with, relates_to, depends_on).
    for a_edge in association_edges:
        payload = a_edge.payload if isinstance(a_edge.payload, dict) else {}
        if payload.get("dormant_since") or payload.get("superseded_by"):
            continue
        rel = str(a_edge.relation_type or "").strip().lower()
        a_name = id_to_name.get(str(a_edge.from_id))
        b_name = id_to_name.get(str(a_edge.to_id))
        if not a_name or not b_name or a_name == b_name:
            continue

        if rel == "disjoint_with":
            dtg.add_disjoint(a_name, b_name)
        elif rel in ("overlaps_with", "relates_to", "depends_on"):
            explicit_w = payload.get("affinity")
            if explicit_w is None:
                explicit_w = payload.get("weight")
            if explicit_w is not None and not isinstance(explicit_w, bool):
                eff_w = _clamp_unit(explicit_w, 0.0)
            else:
                conf = _clamp_unit(payload.get("confidence"), 1.0)
                base_w = (
                    overlaps_with_weight
                    if rel == "overlaps_with"
                    else (relates_to_weight if rel == "relates_to" else depends_on_weight)
                )
                eff_w = max(0.0, min(1.0, conf * base_w))
            if eff_w > 0.0:
                dtg.add_overlap(a_name, b_name, eff_w, symmetric=True)

    # 3. Declarative disjoint pairs from persisted OntologySpec.
    if ontology_spec is not None and getattr(ontology_spec, "disjoint_with", None):
        for pair in ontology_spec.disjoint_with:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            a_raw, b_raw = str(pair[0] or "").strip(), str(pair[1] or "").strip()
            if a_raw and b_raw and normalize_domain_name(a_raw) != normalize_domain_name(b_raw):
                dtg.add_disjoint(a_raw, b_raw)

    # 4. Caller-supplied domain stakes overrides (e.g. {"doctor": "high"}).
    if domain_stakes:
        for dom, st in domain_stakes.items():
            if dom and str(dom).strip():
                dtg.set_stakes(str(dom), str(st))

    return dtg


def merge_chunk_signals(
    chunk_signals: Sequence[Optional[Mapping[str, Any]]],
    *,
    now: Optional[datetime] = None,
    squash: str = "tanh",
) -> Dict[str, Any]:
    """Sum decayed latent signal channels across sibling chunks of one document source.

    Preserves exact continuous-time additivity for ``trust`` and every
    ``value_credit:<domain>`` channel so ``evaluate_domain_trust`` can score
    multi-chunk document sources identically to single entity vertices.
    """
    ts_now = utc_now(now)
    channel_names: Set[str] = set()
    for sig in chunk_signals:
        if isinstance(sig, Mapping):
            for k in sig.keys():
                if isinstance(k, str) and k.strip():
                    channel_names.add(k)
    if not channel_names:
        return {}

    merged: Dict[str, Any] = {}
    ts_iso = ts_now.isoformat()
    for ch in sorted(channel_names):
        total_dz = 0.0
        total_pz = 0.0
        informed = False
        eff_squash = squash
        for sig in chunk_signals:
            if not isinstance(sig, Mapping) or ch not in sig:
                continue
            r = evaluate_signal_channel(dict(sig), ch, now=ts_now)
            if r.updated_at is not None and abs(r.direct_z + r.propagated_z) > 1e-9:
                total_dz += r.direct_z
                total_pz += r.propagated_z
                eff_squash = r.squash or squash
                informed = True
        if informed:
            merged[ch] = {
                "direct_z": total_dz,
                "propagated_z": total_pz,
                "updated_at": ts_iso,
                "half_life_seconds": None,
                "squash": eff_squash,
            }
    return merged


def collect_transferred_source_domains(reading: DomainTrustReading) -> Tuple[str, ...]:
    """Extract canonical source domains that transferred competence into *reading*."""
    found: Set[str] = set()
    for item in reading.evidence_details:
        kind = item.get("kind")
        if kind == "transferred_domain":
            sd = item.get("source_domain")
            if isinstance(sd, str) and sd.strip():
                found.add(sd.strip().lower())
        elif kind == "multihop_endorser":
            for sd in item.get("source_domains") or ():
                if isinstance(sd, str) and sd.strip() and sd.strip().lower() != reading.domain:
                    found.add(sd.strip().lower())
    return tuple(sorted(found))


__all__ = [
    "DEFAULT_DEPENDS_ON_WEIGHT",
    "DEFAULT_EMBEDDING_THRESHOLD",
    "DEFAULT_ENDORSEMENT_PREDICATES",
    "DEFAULT_HIERARCHY_DECAY",
    "DEFAULT_INTEGRITY_CHANNEL",
    "DEFAULT_MAX_HIERARCHY_DEPTH",
    "DEFAULT_OVERLAPS_WITH_WEIGHT",
    "DEFAULT_RELATES_TO_WEIGHT",
    "VALID_DOMAIN_STAKES",
    "VALID_HIERARCHY_RELATIONS",
    "DomainAffinityResult",
    "DomainTransferGraph",
    "DomainTrustReading",
    "MultihopContribution",
    "apply_empirical_damping_on_miss",
    "build_domain_transfer_graph_from_records",
    "collect_transferred_source_domains",
    "evaluate_domain_trust",
    "extract_domain_credit_readings",
    "merge_chunk_signals",
    "normalize_domain_name",
]
