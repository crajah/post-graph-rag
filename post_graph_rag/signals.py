"""RAG-aware Signals policies, built-in channels, and retrieval modulation helpers.

Builds on ``post-graph>=1.19.0`` Signals with knowledge-graph-specific rules:
- Bi-temporal and dormancy safety: ripples never traverse expired (``t_expired``),
  superseded (``superseded_by``), or dormant (``dormant_since``) relations.
- Weight normalization: handles both ``confidence`` in ``(0, 1]`` (concept links)
  and ``weight`` in ``1..10`` (extracted relations).
- Built-in overridable RAG channels (``trust``, ``salience``, ``relevance``)
  plus support for arbitrary custom entity/concept property channels.
- Multiplicative retrieval score modulation that is strictly neutral (1.0x)
  when an item carries no signal.
"""

from __future__ import annotations

import dataclasses
import math
from datetime import datetime
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from post_graph import (
    InferredSignal,
    RipplePolicy,
    RippleReceipt,
    SignalReading,
    SignalSpec,
    evaluate_signal_channel,
)
from post_graph.signals import compute_step_attenuation, cosine_similarity, utc_now

SIGNAL_VERTEX_TABLES: Tuple[str, ...] = ("entities", "concepts", "documents", "communities")
SIGNAL_EDGE_TABLES: Tuple[str, ...] = (
    "relations",
    "entity_concepts",
    "concept_associations",
    "concept_hierarchy",
    "doc_mentions",
)

DEFAULT_ENTITY_RIPPLE_EDGES: Tuple[str, ...] = ("relations", "entity_concepts")
DEFAULT_CONCEPT_RIPPLE_EDGES: Tuple[str, ...] = (
    "concept_hierarchy",
    "concept_associations",
    "entity_concepts",
)
DEFAULT_DOCUMENT_RIPPLE_EDGES: Tuple[str, ...] = ("doc_mentions",)
DEFAULT_RELATION_BRIDGE_EDGES: Tuple[str, ...] = ("relations",)

#: Default half-lives (in seconds) for built-in RAG memory channels.
TRUST_HALF_LIFE_SECONDS: float = 90.0 * 86400.0
SALIENCE_HALF_LIFE_SECONDS: float = 14.0 * 86400.0
RELEVANCE_HALF_LIFE_SECONDS: float = 30.0 * 86400.0

VALID_SIGNAL_SCOPES = frozenset({"space", "realm"})


def normalize_rag_edge_weight(payload: Optional[Dict[str, Any]]) -> float:
    """Extract a normalized edge affinity weight in ``(0.0, 1.0]`` from a RAG edge payload."""
    if not isinstance(payload, dict):
        return 1.0
    conf = payload.get("confidence")
    if isinstance(conf, (int, float)) and not isinstance(conf, bool) and math.isfinite(conf):
        c = float(conf)
        if 0.0 <= c <= 1.0:
            return c
    raw_w = payload.get("weight")
    if isinstance(raw_w, (int, float)) and not isinstance(raw_w, bool) and math.isfinite(raw_w):
        w = float(raw_w)
        if w <= 0.0:
            return 0.0
        if w <= 1.0:
            return w
        # Extracted relations in post-graph-rag typically use a 1..10 weight scale.
        return min(1.0, w / 10.0)
    return 1.0


def is_edge_active_for_ripple(edge: Any) -> bool:
    """Return False if *edge* is bi-temporally expired, superseded, or dormant."""
    payload = getattr(edge, "payload", None)
    if not isinstance(payload, dict):
        return True
    if payload.get("t_expired"):
        return False
    if payload.get("superseded_by"):
        return False
    if payload.get("dormant_since"):
        return False
    return True


def make_rag_attenuation_metric(
    *,
    hop_decay: float = 0.5,
    use_embedding_similarity: bool = False,
    allow_sign_inversion: bool = True,
    edge_signal: Optional[str] = None,
    relation_types: Optional[Sequence[str]] = None,
    exclude_relation_types: Optional[Sequence[str]] = None,
    min_edge_weight: float = 0.0,
    exclude_entity_ids: Optional[Sequence[str]] = None,
    now: Optional[datetime] = None,
) -> Callable[[Any, Any, Any, int], float]:
    """Create a RAG-aware ``metric_fn(src, edge, dst, hop) -> float`` for ``RipplePolicy``.

    Skips expired, superseded, and dormant relations, applies normalized edge
    weight (or a named ``edge_signal``), respects negated relations, and
    optionally scales by vertex embedding cosine similarity.

    Optional isolation filters:
    - ``relation_types``: allowlist of edge relation types (case-insensitive).
    - ``exclude_relation_types``: denylist of edge relation types (case-insensitive).
    - ``min_edge_weight``: skip edges whose normalized affinity is below this floor.
    - ``exclude_entity_ids``: block traversal through shared bridge hub vertex IDs.
    """
    allowed_rels = (
        frozenset(str(r).strip().lower() for r in relation_types if str(r).strip())
        if relation_types is not None
        else None
    )
    blocked_rels = (
        frozenset(str(r).strip().lower() for r in exclude_relation_types if str(r).strip())
        if exclude_relation_types is not None
        else frozenset()
    )
    blocked_nodes = (
        frozenset(str(nid) for nid in exclude_entity_ids if str(nid))
        if exclude_entity_ids is not None
        else frozenset()
    )
    min_w = max(0.0, float(min_edge_weight))

    def _metric(src: Any, edge: Any, dst: Any, hop: int) -> float:
        if not is_edge_active_for_ripple(edge):
            return 0.0
        if blocked_nodes:
            src_id = str(getattr(src, "id", ""))
            dst_id = str(getattr(dst, "id", ""))
            src_is_entity = getattr(src, "table_name", None) in (None, "entities")
            dst_is_entity = getattr(dst, "table_name", None) in (None, "entities")
            # Never propagate *out of* a blocked bridge hub on hop > 1, nor *into* one
            if (dst_is_entity and dst_id in blocked_nodes) or (
                hop > 1 and src_is_entity and src_id in blocked_nodes
            ):
                return 0.0

        rel_type = str(getattr(edge, "relation_type", "") or "").strip().lower()
        if allowed_rels is not None and rel_type not in allowed_rels:
            return 0.0
        if blocked_rels and rel_type in blocked_rels:
            return 0.0

        payload = getattr(edge, "payload", None)
        payload_dict = payload if isinstance(payload, dict) else {}
        if getattr(dst, "payload", None) and isinstance(dst.payload, dict):
            if dst.payload.get("dormant_since"):
                return 0.0

        factor = float(hop_decay)
        if edge_signal is not None:
            w = edge.signal_value(edge_signal, now=now)
            if abs(w) < min_w:
                return 0.0
            factor *= w
        else:
            norm_w = normalize_rag_edge_weight(payload_dict)
            if norm_w < min_w:
                return 0.0
            factor *= norm_w

        if payload_dict.get("negated"):
            if allow_sign_inversion:
                factor = -factor
            else:
                return 0.0

        if use_embedding_similarity:
            cos = cosine_similarity(
                getattr(src, "embedding", None), getattr(dst, "embedding", None)
            )
            if cos is None:
                return 0.0
            factor *= cos

        if factor < 0.0 and not allow_sign_inversion:
            return 0.0
        return factor

    return _metric


def build_rag_ripple_policy(
    *,
    kind: str = "entity",
    scope: str = "space",
    max_hops: int = 2,
    max_targets: int = 250,
    min_magnitude: float = 0.01,
    hop_decay: float = 0.5,
    degree_damping: bool = True,
    allow_sign_inversion: bool = True,
    use_embedding_similarity: bool = False,
    edge_signal: Optional[str] = None,
    edge_tables: Optional[Sequence[str]] = None,
    bridge_edge_tables: Optional[Sequence[str]] = None,
    path_aggregation: str = "max",
    direction: str = "both",
    materialize_edges: bool = False,
    relation_types: Optional[Sequence[str]] = None,
    exclude_relation_types: Optional[Sequence[str]] = None,
    min_edge_weight: float = 0.0,
    exclude_entity_ids: Optional[Sequence[str]] = None,
    now: Optional[datetime] = None,
) -> RipplePolicy:
    """Construct a RAG-aware ``RipplePolicy`` with bi-temporal/dormant filtering."""
    if edge_tables is not None:
        eff_edges: Tuple[str, ...] = tuple(edge_tables)
    elif kind == "concept":
        eff_edges = DEFAULT_CONCEPT_RIPPLE_EDGES
    elif kind == "document":
        eff_edges = DEFAULT_DOCUMENT_RIPPLE_EDGES
    else:
        eff_edges = DEFAULT_ENTITY_RIPPLE_EDGES

    eff_bridges: Tuple[str, ...] = (
        tuple(bridge_edge_tables)
        if bridge_edge_tables is not None
        else DEFAULT_RELATION_BRIDGE_EDGES
    )

    return RipplePolicy(
        max_hops=max_hops,
        max_targets=max_targets,
        min_magnitude=min_magnitude,
        hop_decay=hop_decay,
        edge_signal=edge_signal,
        use_embedding_similarity=use_embedding_similarity,
        degree_damping=degree_damping,
        allow_sign_inversion=allow_sign_inversion,
        path_aggregation=path_aggregation,
        direction=direction,
        scope=scope,
        edge_tables=eff_edges,
        bridge_edge_tables=eff_bridges,
        materialize_edges=materialize_edges,
        metric_fn=make_rag_attenuation_metric(
            hop_decay=hop_decay,
            use_embedding_similarity=use_embedding_similarity,
            allow_sign_inversion=allow_sign_inversion,
            edge_signal=edge_signal,
            relation_types=relation_types,
            exclude_relation_types=exclude_relation_types,
            min_edge_weight=min_edge_weight,
            exclude_entity_ids=exclude_entity_ids,
            now=now,
        ),
    )


def with_excluded_entity_ids(
    policy: RipplePolicy,
    exclude_entity_ids: Sequence[str],
    *,
    now: Optional[datetime] = None,
) -> RipplePolicy:
    """Return a derived ``RipplePolicy`` that additionally blocks *exclude_entity_ids*.

    Never mutates *policy*. Preserves any existing ``metric_fn`` (including prior
    ``exclude_entity_ids``, relation filters, and weight floors) or declarative
    policy fields when ``metric_fn`` is unset.
    """
    blocked = frozenset(str(nid) for nid in exclude_entity_ids if str(nid))
    if not blocked:
        return dataclasses.replace(policy)

    orig_metric = policy.metric_fn
    ts_now = utc_now(now)

    def _wrapped_metric(src: Any, edge: Any, dst: Any, hop: int) -> float:
        src_id = str(getattr(src, "id", ""))
        dst_id = str(getattr(dst, "id", ""))
        src_is_entity = getattr(src, "table_name", None) in (None, "entities")
        dst_is_entity = getattr(dst, "table_name", None) in (None, "entities")
        if (dst_is_entity and dst_id in blocked) or (
            hop > 1 and src_is_entity and src_id in blocked
        ):
            return 0.0
        if orig_metric is not None:
            return float(orig_metric(src, edge, dst, hop))
        return float(compute_step_attenuation(src, edge, dst, hop, policy, now=ts_now))

    return dataclasses.replace(policy, metric_fn=_wrapped_metric)


def build_default_rag_signal_specs(scope: str = "space") -> Dict[str, SignalSpec]:
    """Return the 3 built-in overridable RAG signal specs (trust, salience, relevance)."""
    return {
        "trust": SignalSpec(
            name="trust",
            half_life_seconds=TRUST_HALF_LIFE_SECONDS,
            squash="tanh",
            policy=build_rag_ripple_policy(
                kind="entity",
                scope=scope,
                max_hops=2,
                hop_decay=0.5,
                degree_damping=True,
                allow_sign_inversion=True,
            ),
            description="Verification and factual confidence feedback (90-day half-life).",
        ),
        "salience": SignalSpec(
            name="salience",
            half_life_seconds=SALIENCE_HALF_LIFE_SECONDS,
            squash="tanh",
            policy=build_rag_ripple_policy(
                kind="entity",
                scope=scope,
                max_hops=2,
                hop_decay=0.6,
                degree_damping=True,
                allow_sign_inversion=False,
            ),
            description="Recency and access memory activation (14-day half-life).",
        ),
        "relevance": SignalSpec(
            name="relevance",
            half_life_seconds=RELEVANCE_HALF_LIFE_SECONDS,
            squash="tanh",
            policy=build_rag_ripple_policy(
                kind="entity",
                scope=scope,
                max_hops=2,
                hop_decay=0.5,
                degree_damping=True,
                allow_sign_inversion=True,
            ),
            description="Task and query usefulness feedback (30-day half-life).",
        ),
    }


def modulate_score(base_score: float, signal_value: float, weight: float) -> float:
    """Modulate a positive retrieval score using a bounded signal in ``[-1, 1]``.

    Strictly neutral (returns ``base_score`` unchanged) when ``signal_value == 0``
    or ``weight == 0``.
    """
    if weight <= 0.0 or signal_value == 0.0:
        return float(base_score)
    clamped_w = max(0.0, min(1.0, float(weight)))
    clamped_s = max(-1.0, min(1.0, float(signal_value)))
    return float(base_score) * (1.0 + clamped_w * clamped_s)


def evaluate_signal_map(
    signals: Optional[Dict[str, Any]],
    *,
    now: Optional[datetime] = None,
    channels: Optional[Sequence[str]] = None,
    min_abs: float = 0.005,
) -> Dict[str, float]:
    """Evaluate all (or selected) non-trivial decayed signal values from a raw JSONB dict."""
    if not isinstance(signals, dict) or not signals:
        return {}
    ts_now = utc_now(now)
    keys = list(channels) if channels is not None else sorted(signals.keys())
    out: Dict[str, float] = {}
    for ch in keys:
        if ch not in signals:
            continue
        reading = evaluate_signal_channel(signals, ch, now=ts_now)
        if abs(reading.value) >= min_abs:
            out[ch] = round(reading.value, 4)
    return out


def format_signal_tag(summary: Optional[Dict[str, float]]) -> str:
    """Format a compact LLM context tag such as ``' [signals: trust=+0.82, green=+0.54]'``."""
    if not summary:
        return ""
    parts = [f"{k}={v:+.2f}" for k, v in summary.items()]
    return f" [signals: {', '.join(parts)}]"


__all__ = [
    "DEFAULT_CONCEPT_RIPPLE_EDGES",
    "DEFAULT_DOCUMENT_RIPPLE_EDGES",
    "DEFAULT_ENTITY_RIPPLE_EDGES",
    "DEFAULT_RELATION_BRIDGE_EDGES",
    "RELEVANCE_HALF_LIFE_SECONDS",
    "SALIENCE_HALF_LIFE_SECONDS",
    "SIGNAL_EDGE_TABLES",
    "SIGNAL_VERTEX_TABLES",
    "TRUST_HALF_LIFE_SECONDS",
    "VALID_SIGNAL_SCOPES",
    "InferredSignal",
    "RipplePolicy",
    "RippleReceipt",
    "SignalReading",
    "SignalSpec",
    "build_default_rag_signal_specs",
    "build_rag_ripple_policy",
    "evaluate_signal_map",
    "format_signal_tag",
    "is_edge_active_for_ripple",
    "make_rag_attenuation_metric",
    "modulate_score",
    "normalize_rag_edge_weight",
    "with_excluded_entity_ids",
]
