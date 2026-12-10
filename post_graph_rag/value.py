"""Deterministic zero-LLM 3-factor Predicted vs. Actual Value layer for post-graph-rag.

Combines three deterministic, explainable factors into ``V_hat in [-1, 1]``:
1. Recommender / Source Earned Value (``w_source``): live ``value_credit``
   (context-qualified smoothed with space baseline) plus ``trust`` across
   provenance sources and 1-hop recommender/author entities.
2. Concept & 1-2 Hop Graph Neighborhood Value (``w_concept_graph``): live
   ``value_credit`` across linked concepts (``entity_concepts``,
   ``concept_hierarchy``) and active non-expired entity neighbors.
3. ``pgvector`` kNN Similarity Over Previously Realized Items (``w_knn``):
   top-k nearest experienced items in the same ``(realm, space)``, weighted
   by cosine similarity (``1.0 - distance``).

Every prediction carries an exact normalized ``attribution`` breakdown so
``record_outcome()`` backpropagates prediction error ``delta = V_actual - V_hat``
strictly along the contributors responsible for that prediction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from post_graph import (
    AttributionContributor,
    CalibrationStats,
    CreditUpdate,
    OutcomeEvent,
    OutcomeReceipt,
    RealizedValue,
    RealizedValueReading,
    RipplePolicy,
    apply_squash,
    evaluate_signal_channel,
    normalize_actual_value,
    normalize_value_context,
    value_channel_name,
    value_credit_channel_name,
)
from post_graph.signals import utc_now

from post_graph_rag.signals import is_edge_active_for_ripple, normalize_rag_edge_weight

#: Default 3-factor weights for cold-start V_hat prediction.
DEFAULT_W_SOURCE: float = 0.45
DEFAULT_W_CONCEPT_GRAPH: float = 0.35
DEFAULT_W_KNN: float = 0.20

#: Precision constant controlling cold-start -> realized blending speed.
DEFAULT_PRIOR_PRECISION: float = 0.75

#: Default time-decay half-life (days) and backpropagation hyperparameters.
DEFAULT_VALUE_HALF_LIFE_DAYS: float = 180.0
DEFAULT_VALUE_LEARNING_RATE: float = 0.35
DEFAULT_VALUE_BASELINE_SPILLOVER: float = 0.25
DEFAULT_KNN_K: int = 5

#: Target kind -> post-graph table mapping.
VALUE_KIND_TO_TABLE: Dict[str, str] = {
    "entity": "entities",
    "document": "documents",
    "relation": "relations",
    "concept": "concepts",
}

#: Relation predicates whose adjacent entity acts as a recommender/source contributor.
RECOMMENDER_PREDICATES: frozenset[str] = frozenset(
    {
        "recommended",
        "recommended_by",
        "recommends",
        "suggested",
        "suggested_by",
        "suggests",
        "authored",
        "authored_by",
        "written_by",
        "wrote",
        "curated",
        "curated_by",
        "published",
        "published_by",
        "reviewed_by",
        "endorsed",
        "endorsed_by",
        "referred_by",
    }
)

#: Default observation confidence weights by outcome kind.
OUTCOME_KIND_DEFAULT_WEIGHTS: Dict[str, float] = {
    "explicit": 1.0,
    "acted_on": 0.50,
    "cited": 0.35,
    "re_retrieved": 0.25,
    "dismissed": 0.25,
}

#: Default signed utility values when implicit feedback omits an explicit numeric score.
IMPLICIT_OUTCOME_DEFAULT_VALUES: Dict[str, float] = {
    "acted_on": 0.75,
    "cited": 0.60,
    "re_retrieved": 0.40,
    "dismissed": -0.60,
}


def resolve_target_table(kind: str) -> Tuple[str, str]:
    """Validate and resolve *kind* (entity|document|relation|concept) to ``(kind, table_name)``."""
    cleaned = str(kind or "").strip().lower()
    if cleaned not in VALUE_KIND_TO_TABLE:
        raise ValueError(
            f"Invalid value target kind {kind!r}. "
            f"Expected one of {sorted(VALUE_KIND_TO_TABLE)}."
        )
    return cleaned, VALUE_KIND_TO_TABLE[cleaned]


def resolve_outcome_weight(outcome_kind: str, weight: Optional[float] = None) -> float:
    """Resolve observation weight from explicit override or outcome-kind defaults."""
    if weight is not None:
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError(f"weight must be a positive number, got {weight!r}.")
        w = float(weight)
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"weight must be finite and > 0.0, got {weight!r}.")
        return w
    kind_key = str(outcome_kind or "explicit").strip().lower()
    return OUTCOME_KIND_DEFAULT_WEIGHTS.get(kind_key, 1.0)


def resolve_actual_value(
    actual_value: Optional[float],
    *,
    outcome_kind: str = "explicit",
    scale: str = "signed",
) -> float:
    """Normalize *actual_value* into ``[-1.0, 1.0]`` or apply implicit kind defaults when None."""
    if actual_value is None:
        kind_key = str(outcome_kind or "").strip().lower()
        if kind_key in IMPLICIT_OUTCOME_DEFAULT_VALUES:
            return IMPLICIT_OUTCOME_DEFAULT_VALUES[kind_key]
        raise ValueError(
            f"actual_value is required for outcome_kind={outcome_kind!r}."
        )
    return normalize_actual_value(actual_value, scale=scale)


@dataclass(frozen=True)
class ValuePrediction:
    """Frozen prediction combining 3-factor V_hat, realized EWMA, uncertainty, and attribution."""

    target_kind: str
    target_table: str
    target_id: str
    target_name: Optional[str]
    predicted_value: float
    realized_value: Optional[float]
    effective_value: float
    uncertainty: float
    observation_count: int
    effective_sample_size: float = 0.0
    context: Optional[str] = None
    attribution: List[AttributionContributor] = field(default_factory=list)
    factor_scores: Dict[str, Optional[float]] = field(default_factory=dict)
    as_of: Optional[datetime] = None
    domain_trust: Optional[Dict[str, Any]] = None
    high_stakes_unverified: bool = False

    def to_summary_dict(self) -> Dict[str, Any]:
        """Return a compact JSON-serializable summary suitable for retrieval annotations."""
        out: Dict[str, Any] = {
            "predicted_value": round(self.predicted_value, 4),
            "realized_value": (
                round(self.realized_value, 4) if self.realized_value is not None else None
            ),
            "effective_value": round(self.effective_value, 4),
            "uncertainty": round(self.uncertainty, 4),
            "observation_count": self.observation_count,
            "context": self.context,
        }
        if self.high_stakes_unverified or self.domain_trust is not None:
            out["high_stakes_unverified"] = bool(self.high_stakes_unverified)
        return out

    def to_dict(self) -> Dict[str, Any]:
        """Return the complete JSON-serializable prediction payload with attribution."""
        out: Dict[str, Any] = {
            "target_kind": self.target_kind,
            "target_table": self.target_table,
            "target_id": self.target_id,
            "target_name": self.target_name,
            "predicted_value": self.predicted_value,
            "realized_value": self.realized_value,
            "effective_value": self.effective_value,
            "uncertainty": self.uncertainty,
            "observation_count": self.observation_count,
            "effective_sample_size": self.effective_sample_size,
            "context": self.context,
            "attribution": [c.to_dict() for c in self.attribution],
            "factor_scores": dict(self.factor_scores),
            "tag": format_value_tag(self).strip(),
            "as_of": self.as_of.isoformat() if self.as_of else None,
        }
        if self.domain_trust is not None or self.high_stakes_unverified:
            out["high_stakes_unverified"] = bool(self.high_stakes_unverified)
            out["domain_trust"] = dict(self.domain_trust) if self.domain_trust is not None else None
        return out


def evaluate_contributor_credit(
    signals: Optional[Dict[str, Any]],
    *,
    context: Optional[str] = None,
    now: Optional[datetime] = None,
    include_trust: bool = False,
) -> Tuple[float, bool]:
    """Evaluate a contributor's live ``value_credit`` (context smoothed with baseline) and optional ``trust``.

    Returns ``(score_in_minus1_to_1, has_learned_evidence)``.
    """
    if not isinstance(signals, dict) or not signals:
        return 0.0, False

    ts_now = utc_now(now)
    eff_ctx = normalize_value_context(context)

    base_ch = value_credit_channel_name(None)
    base_r = evaluate_signal_channel(signals, base_ch, now=ts_now)
    has_base = base_r.updated_at is not None and abs(base_r.direct_z + base_r.propagated_z) > 1e-9

    if eff_ctx is None:
        vc = base_r.value
        vc_informed = has_base
    else:
        ctx_ch = value_credit_channel_name(eff_ctx)
        ctx_r = evaluate_signal_channel(signals, ctx_ch, now=ts_now)
        ctx_z = ctx_r.direct_z + ctx_r.propagated_z
        has_ctx = ctx_r.updated_at is not None and abs(ctx_z) > 1e-9
        if has_ctx:
            # Direct in-context evidence leads without diluting toward spillover baseline.
            vc = ctx_r.value
            vc_informed = True
        elif has_base:
            # Unseen context falls back gently to space baseline spillover.
            vc = base_r.value
            vc_informed = True
        else:
            vc = 0.0
            vc_informed = False

    score = vc
    informed = vc_informed

    if include_trust:
        trust_r = evaluate_signal_channel(signals, "trust", now=ts_now)
        has_trust = trust_r.updated_at is not None and abs(trust_r.value) > 1e-9
        if has_trust:
            if vc_informed:
                score = 0.8 * vc + 0.2 * trust_r.value
            else:
                score = 0.5 * trust_r.value
                informed = True

    return max(-1.0, min(1.0, float(score))), informed


def aggregate_source_chunks_credit(
    chunk_signals: Sequence[Optional[Dict[str, Any]]],
    *,
    context: Optional[str] = None,
    now: Optional[datetime] = None,
    squash: str = "tanh",
) -> Tuple[float, bool]:
    """Aggregate continuous-time latent ``value_credit`` and ``trust`` across sibling chunks of one source.

    Summing decayed latent ``z`` across chunks sharing a ``source`` and applying the
    bounded squash is mathematically identical to a single continuous-time accumulator
    for that recommender source while keeping per-chunk auditability intact.
    """
    if not chunk_signals:
        return 0.0, False

    ts_now = utc_now(now)
    eff_ctx = normalize_value_context(context)
    base_ch = value_credit_channel_name(None)
    ctx_ch = value_credit_channel_name(eff_ctx) if eff_ctx is not None else None

    total_base_z = 0.0
    total_ctx_z = 0.0
    total_trust_z = 0.0
    has_base = False
    has_ctx = False
    has_trust = False

    for sig in chunk_signals:
        if not isinstance(sig, dict) or not sig:
            continue
        br = evaluate_signal_channel(sig, base_ch, now=ts_now)
        bz = br.direct_z + br.propagated_z
        if br.updated_at is not None and abs(bz) > 1e-9:
            total_base_z += bz
            has_base = True
        if ctx_ch is not None:
            cr = evaluate_signal_channel(sig, ctx_ch, now=ts_now)
            cz = cr.direct_z + cr.propagated_z
            if cr.updated_at is not None and abs(cz) > 1e-9:
                total_ctx_z += cz
                has_ctx = True
        tr = evaluate_signal_channel(sig, "trust", now=ts_now)
        tz = tr.direct_z + tr.propagated_z
        if tr.updated_at is not None and abs(tz) > 1e-9:
            total_trust_z += tz
            has_trust = True

    base_val = apply_squash(total_base_z, squash) if has_base else 0.0
    if eff_ctx is None:
        vc = base_val
        vc_informed = has_base
    elif has_ctx:
        # Direct in-context credit leads without artificial shrinkage toward spillover baseline.
        vc = apply_squash(total_ctx_z, squash)
        vc_informed = True
    elif has_base:
        vc = base_val
        vc_informed = True
    else:
        vc = 0.0
        vc_informed = False

    score = vc
    informed = vc_informed
    if has_trust:
        trust_val = apply_squash(total_trust_z, squash)
        if vc_informed:
            score = 0.8 * vc + 0.2 * trust_val
        else:
            score = 0.5 * trust_val
            informed = True

    return max(-1.0, min(1.0, float(score))), informed


def build_rag_value_neighborhood_policy(
    *,
    kind: str = "entity",
    scope: str = "space",
    max_hops: int = 2,
    max_targets: int = 64,
    hop_decay: float = 0.5,
    exclude_entity_ids: Optional[Sequence[str]] = None,
    recommender_entity_ids_out: Optional[Set[str]] = None,
    now: Optional[datetime] = None,
) -> RipplePolicy:
    """Build a bi-temporally safe 1-2 hop ``RipplePolicy`` for Factor 2 value prediction.

    Skips expired, superseded, and dormant edges/vertices, walks ``entity_concepts``
    strictly from entities to concepts and ``concept_hierarchy`` strictly upward to
    parent concepts, and records 1-hop recommender/author entity IDs in
    *recommender_entity_ids_out* when supplied.
    """
    blocked = (
        frozenset(str(nid) for nid in exclude_entity_ids if str(nid))
        if exclude_entity_ids
        else frozenset()
    )
    if kind == "concept":
        edge_tables: Tuple[str, ...] = ("concept_hierarchy", "concept_associations")
    else:
        edge_tables = ("relations", "entity_concepts", "concept_hierarchy")

    def _metric(src: Any, edge: Any, dst: Any, hop: int) -> float:
        if not is_edge_active_for_ripple(edge):
            return 0.0
        dst_payload = getattr(dst, "payload", None)
        if isinstance(dst_payload, dict) and dst_payload.get("dormant_since"):
            return 0.0

        src_table = getattr(src, "table_name", None)
        dst_table = getattr(dst, "table_name", None)
        edge_table = getattr(edge, "table_name", None)

        if blocked and dst_table == "entities" and str(getattr(dst, "id", "")) in blocked:
            return 0.0
        if (
            blocked
            and hop > 1
            and src_table == "entities"
            and str(getattr(src, "id", "")) in blocked
        ):
            return 0.0

        # Do not fan back out from a Concept vertex to all sibling entities.
        if edge_table == "entity_concepts":
            if not (src_table == "entities" and dst_table == "concepts"):
                return 0.0

        # Traverse concept_hierarchy strictly child -> parent (from_id -> to_id).
        if edge_table == "concept_hierarchy":
            if str(getattr(edge, "from_id", "")) != str(getattr(src, "id", "")):
                return 0.0

        # Skip negated edges so denied attributes do not pollute positive attribution.
        edge_payload = getattr(edge, "payload", None)
        if isinstance(edge_payload, dict) and edge_payload.get("negated"):
            return 0.0

        rel_type = str(getattr(edge, "relation_type", "") or "").strip().lower()
        if (
            recommender_entity_ids_out is not None
            and hop == 1
            and edge_table == "relations"
            and dst_table == "entities"
            and rel_type in RECOMMENDER_PREDICATES
        ):
            recommender_entity_ids_out.add(str(getattr(dst, "id", "")))

        norm_w = normalize_rag_edge_weight(edge_payload if isinstance(edge_payload, dict) else None)
        if norm_w <= 0.0:
            return 0.0
        return float(hop_decay) * norm_w

    return RipplePolicy(
        max_hops=max_hops,
        max_targets=max_targets,
        min_magnitude=0.01,
        hop_decay=hop_decay,
        degree_damping=False,
        allow_sign_inversion=False,
        path_aggregation="max",
        direction="both",
        scope=scope,
        edge_tables=edge_tables,
        metric_fn=_metric,
    )


def combine_three_factor_prediction(
    *,
    target_kind: str,
    target_table: str,
    target_id: str,
    target_name: Optional[str],
    context: Optional[str],
    source_items: Sequence[Tuple[AttributionContributor, float, bool]],
    concept_graph_items: Sequence[Tuple[AttributionContributor, float, bool]],
    knn_items: Sequence[Tuple[AttributionContributor, float, bool]],
    realized: Optional[RealizedValue] = None,
    w_source: float = DEFAULT_W_SOURCE,
    w_concept_graph: float = DEFAULT_W_CONCEPT_GRAPH,
    w_knn: float = DEFAULT_W_KNN,
    prior_precision: float = DEFAULT_PRIOR_PRECISION,
    prior_mean: float = 0.0,
    now: Optional[datetime] = None,
    domain_trust: Optional[Dict[str, Any]] = None,
    high_stakes_unverified: bool = False,
    min_uncertainty: Optional[float] = None,
) -> ValuePrediction:
    """Combine the 3 factors into a normalized ``ValuePrediction`` with uncertainty & blending.

    Each factor item is ``(raw_contributor, signal_score_in_[-1,1], has_learned_evidence)``
    where ``raw_contributor.share`` is its positive intra-factor weight.

    When *prior_mean* is non-zero, uninformed cold-start mass falls back to
    *prior_mean* (instead of ``0.0``), and precision-weighted blending pools
    ``prior_precision * v_hat`` with ``blend_n * realized_val`` cleanly.
    With default ``prior_mean=0.0``, behavior is bit-for-bit identical to baseline.
    """
    if isinstance(prior_mean, bool) or not isinstance(prior_mean, (int, float)):
        raise ValueError(f"prior_mean must be a finite number in [-1.0, 1.0], got {prior_mean!r}.")
    eff_prior_mean = float(prior_mean)
    if not math.isfinite(eff_prior_mean) or eff_prior_mean < -1.0 - 1e-9 or eff_prior_mean > 1.0 + 1e-9:
        raise ValueError(f"prior_mean must be in [-1.0, 1.0], got {prior_mean!r}.")
    eff_prior_mean = max(-1.0, min(1.0, eff_prior_mean))

    ts_now = utc_now(now)
    eff_ctx = normalize_value_context(context)

    factor_inputs: List[Tuple[str, float, List[Tuple[AttributionContributor, float, bool]]]] = [
        ("source", max(0.0, float(w_source)), [x for x in source_items if x[0].share > 0.0]),
        (
            "concept_graph",
            max(0.0, float(w_concept_graph)),
            [x for x in concept_graph_items if x[0].share > 0.0],
        ),
        ("knn", max(0.0, float(w_knn)), [x for x in knn_items if x[0].share > 0.0]),
    ]

    active_weight_sum = sum(w for _, w, items in factor_inputs if items and w > 0.0)
    attribution: List[AttributionContributor] = []
    factor_scores: Dict[str, Optional[float]] = {
        "source": None,
        "concept_graph": None,
        "knn": None,
    }
    informed_share = 0.0

    if active_weight_sum > 0.0:
        for fname, fweight, items in factor_inputs:
            if not items or fweight <= 0.0:
                continue
            norm_fweight = fweight / active_weight_sum
            intra_sum = sum(item[0].share for item in items)
            if intra_sum <= 0.0:
                continue
            f_val = 0.0
            for raw_c, sig_score, is_informed in items:
                clamped_score = max(-1.0, min(1.0, float(sig_score)))
                eff_score = (
                    clamped_score
                    if is_informed
                    else (eff_prior_mean if abs(clamped_score) <= 1e-12 else clamped_score)
                )
                intra_share = raw_c.share / intra_sum
                global_share = norm_fweight * intra_share
                f_val += intra_share * eff_score
                if is_informed:
                    informed_share += global_share
                attribution.append(
                    AttributionContributor(
                        table=raw_c.table,
                        id=raw_c.id,
                        role=raw_c.role,
                        share=global_share,
                        label=raw_c.label,
                        predicted_signal=eff_score,
                    )
                )
            factor_scores[fname] = max(-1.0, min(1.0, f_val))

    # Deduplicate any accidental duplicate (table, id, role) contributors while preserving exact total.
    merged_map: Dict[Tuple[str, str, str], AttributionContributor] = {}
    for c in attribution:
        key = (c.table, c.id, c.role)
        prev = merged_map.get(key)
        if prev is None:
            merged_map[key] = c
        else:
            tot_share = prev.share + c.share
            p_sig = prev.predicted_signal or 0.0
            c_sig = c.predicted_signal or 0.0
            avg_sig = (prev.share * p_sig + c.share * c_sig) / tot_share if tot_share > 0 else 0.0
            merged_map[key] = AttributionContributor(
                table=c.table,
                id=c.id,
                role=c.role,
                share=tot_share,
                label=prev.label or c.label,
                predicted_signal=max(-1.0, min(1.0, avg_sig)),
            )
    final_attr = sorted(merged_map.values(), key=lambda c: (-c.share, c.role, c.table, c.id))

    if final_attr:
        v_hat = sum(c.share * (c.predicted_signal or 0.0) for c in final_attr)
        v_hat = max(-1.0, min(1.0, v_hat))
        contrib_var = sum(
            c.share * (((c.predicted_signal or 0.0) - v_hat) ** 2) for c in final_attr
        )
        contrib_std = min(1.0, math.sqrt(max(0.0, contrib_var)))
        unc_pred = min(
            1.0,
            max(0.25, 0.35 + 0.55 * (1.0 - min(1.0, informed_share)) + 0.35 * contrib_std),
        )
    else:
        v_hat = eff_prior_mean
        unc_pred = 1.0

    # Cold-start to realized precision-weighted blending.
    realized_val: Optional[float] = realized.value if realized is not None else None
    obs_count = int(realized.observation_count) if realized is not None else 0
    n_eff = float(realized.effective_sample_size) if realized is not None else 0.0

    if realized is not None and realized_val is not None:
        if n_eff > 0.0:
            blend_n = n_eff
        elif realized.baseline_effective_sample_size > 0.0:
            # Unseen in this specific context, gently informed by space baseline.
            blend_n = min(realized.baseline_effective_sample_size, 1.0) * 0.5
        else:
            blend_n = 0.0

        if blend_n > 0.0:
            eff_prec = max(0.0, float(prior_precision))
            num = eff_prec * v_hat + blend_n * realized_val
            den = eff_prec + blend_n
            alpha = blend_n / den if eff_prec > 0.0 else 1.0
            effective_val = max(-1.0, min(1.0, num / den)) if den > 0.0 else realized_val
            uncertainty = max(
                0.0, min(1.0, (1.0 - alpha) * unc_pred + alpha * float(realized.uncertainty))
            )
        else:
            effective_val = v_hat
            uncertainty = unc_pred
    else:
        effective_val = v_hat
        uncertainty = unc_pred

    if min_uncertainty is not None and obs_count == 0:
        uncertainty = max(uncertainty, max(0.0, min(1.0, float(min_uncertainty))))

    return ValuePrediction(
        target_kind=target_kind,
        target_table=target_table,
        target_id=str(target_id),
        target_name=target_name,
        predicted_value=v_hat,
        realized_value=realized_val,
        effective_value=effective_val,
        uncertainty=uncertainty,
        observation_count=obs_count,
        effective_sample_size=n_eff,
        context=eff_ctx,
        attribution=final_attr,
        factor_scores=factor_scores,
        as_of=ts_now,
        domain_trust=domain_trust,
        high_stakes_unverified=bool(high_stakes_unverified),
    )


def format_value_tag(
    value_info: Union[ValuePrediction, Dict[str, Any], None],
) -> str:
    """Format a compact LLM synthesis prompt value tag.

    Examples:
    - ``' [value: predicted=+0.82 (unseen, unc=0.41)]'``
    - ``' [value: realized=+0.91 (3 visits, pred=+0.78)]'``
    """
    if value_info is None:
        return ""
    if isinstance(value_info, ValuePrediction):
        pred = value_info.predicted_value
        real = value_info.realized_value
        unc = value_info.uncertainty
        cnt = value_info.observation_count
    elif isinstance(value_info, dict):
        if "predicted_value" not in value_info and "effective_value" not in value_info:
            return ""
        pred = float(value_info.get("predicted_value", 0.0))
        raw_real = value_info.get("realized_value")
        real = float(raw_real) if raw_real is not None else None
        unc = float(value_info.get("uncertainty", 1.0))
        cnt = int(value_info.get("observation_count", 0))
    else:
        return ""

    if real is None:
        return f" [value: predicted={pred:+.2f} (unseen, unc={unc:.2f})]"
    if cnt > 0:
        visits = f"{cnt} visit" if cnt == 1 else f"{cnt} visits"
    else:
        visits = "baseline"
    return f" [value: realized={real:+.2f} ({visits}, pred={pred:+.2f})]"


__all__ = [
    "DEFAULT_KNN_K",
    "DEFAULT_PRIOR_PRECISION",
    "DEFAULT_VALUE_BASELINE_SPILLOVER",
    "DEFAULT_VALUE_HALF_LIFE_DAYS",
    "DEFAULT_VALUE_LEARNING_RATE",
    "DEFAULT_W_CONCEPT_GRAPH",
    "DEFAULT_W_KNN",
    "DEFAULT_W_SOURCE",
    "IMPLICIT_OUTCOME_DEFAULT_VALUES",
    "OUTCOME_KIND_DEFAULT_WEIGHTS",
    "RECOMMENDER_PREDICATES",
    "VALUE_KIND_TO_TABLE",
    "AttributionContributor",
    "CalibrationStats",
    "CreditUpdate",
    "OutcomeEvent",
    "OutcomeReceipt",
    "RealizedValue",
    "RealizedValueReading",
    "ValuePrediction",
    "aggregate_source_chunks_credit",
    "build_rag_value_neighborhood_policy",
    "combine_three_factor_prediction",
    "evaluate_contributor_credit",
    "format_value_tag",
    "normalize_actual_value",
    "normalize_value_context",
    "resolve_actual_value",
    "resolve_outcome_weight",
    "resolve_target_table",
    "value_channel_name",
    "value_credit_channel_name",
]
