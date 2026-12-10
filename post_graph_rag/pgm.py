"""RAG & ontology Factor Graph compiler, Signals bridge, and prompt belief formatting.

Composes cleanly with Continuous-Time Signals (``post-graph>=1.19.0``) and the
Discrete Factor Graph substrate (``post_graph.pgm``):
- Signals remain the fast local time-decaying activation layer (``[-1, 1]``).
- This module compiles decayed signal values, extraction confidences,
  corroboration counts, negation polarity, functional/exclusive predicate rules,
  and concept/ontology constraints into a ``FactorGraph`` and solves for
  globally consistent calibrated posteriors, entropy, conflict scores, and
  latent source reliabilities ``E[R_d]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from post_graph import (
    AtMostOneMutexFactor,
    BeliefResult,
    DomainTransferGraph,
    Edge,
    Factor,
    FactorGraph,
    FactorVariable,
    NoisyOrFactor,
    PairwiseFactor,
    SolveReport,
    SourceReliabilityFactor,
    UnaryPotentialFactor,
    normalize_domain_name,
    solve_factor_graph,
)

from post_graph_rag.extractor import normalise_predicate
from post_graph_rag.models import OntologySpec

DEFAULT_SOURCE_RELIABILITY_BINS: Tuple[str, ...] = ("0.1", "0.3", "0.5", "0.7", "0.9")
DEFAULT_SOURCE_RELIABILITY_VALUES: Tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9)
DEFAULT_SIGNAL_BETA: float = 2.0
DEFAULT_MUTEX_EPSILON: float = 0.01
DEFAULT_IMPLICATION_EPSILON: float = 0.05
DEFAULT_DOMAIN_COUPLING_STRENGTH: float = 8.0

_FACT_PREFIX = "edge:relations:"
_SOURCE_PREFIX = "vertex:documents:"
_CONCEPT_GROUNDING_PREFIX = "grounding:entity_concepts:"


def fact_var_id(edge_id: Any) -> str:
    """Stable FactorVariable ID for a relation edge."""
    return f"{_FACT_PREFIX}{edge_id}"


def source_var_id(doc_key: str) -> str:
    """Stable FactorVariable ID for a contributing source document."""
    return f"{_SOURCE_PREFIX}{doc_key}"


def domain_source_var_id(doc_key: str, domain: str) -> str:
    """Stable FactorVariable ID for a domain-conditioned source reliability ``R_{d, domain}``."""
    return f"{_SOURCE_PREFIX}{doc_key}@{normalize_domain_name(domain)}"


def parse_domain_source_var_id(var_id: str) -> Optional[Tuple[str, str]]:
    """Extract ``(doc_key, domain)`` from a domain-conditioned source variable ID, or None."""
    if not isinstance(var_id, str) or not var_id.startswith(_SOURCE_PREFIX):
        return None
    tail = var_id[len(_SOURCE_PREFIX) :]
    if "@" not in tail:
        return None
    dk, dom = tail.rsplit("@", 1)
    if not dk or not dom:
        return None
    return dk, dom


def build_domain_coupling_log_table(
    affinity: float,
    *,
    coupling_strength: float = DEFAULT_DOMAIN_COUPLING_STRENGTH,
    values: Tuple[float, ...] = DEFAULT_SOURCE_RELIABILITY_VALUES,
) -> Tuple[Tuple[float, ...], ...]:
    """Build a ``K x K`` pairwise log-potential table coupling ``R_{d, dom1}`` and ``R_{d, dom2}``.

    Uses a Gaussian quadratic smoothness potential ``-coupling_strength * affinity * (r_i - r_j)^2``
    so higher domain affinity produces tighter reliability coupling while ``affinity == 0``
    yields an uninformative flat table (and disjoint domains omit the factor completely).
    """
    aff = max(0.0, min(1.0, float(affinity)))
    lam = max(0.0, float(coupling_strength)) * aff
    return tuple(
        tuple(-lam * ((float(ri) - float(rj)) ** 2) for rj in values)
        for ri in values
    )


def concept_grounding_var_id(entity_id: Any, concept_id: Any) -> str:
    """Stable FactorVariable ID for an entity-to-concept membership assertion."""
    return f"{_CONCEPT_GROUNDING_PREFIX}{entity_id}:{concept_id}"


def parse_fact_edge_id(var_id: str) -> Optional[str]:
    """Extract the relation edge ID from a fact variable ID, or None."""
    if isinstance(var_id, str) and var_id.startswith(_FACT_PREFIX):
        return var_id[len(_FACT_PREFIX) :]
    return None


def parse_source_doc_key(var_id: str) -> Optional[str]:
    """Extract the source ``doc_key`` from a source reliability variable ID, or None."""
    if isinstance(var_id, str) and var_id.startswith(_SOURCE_PREFIX):
        return var_id[len(_SOURCE_PREFIX) :]
    return None


def signal_to_log_odds(
    signal_value: float,
    *,
    beta: float = DEFAULT_SIGNAL_BETA,
    eps: float = 1e-4,
) -> float:
    """Map a bounded Continuous-Time Signal ``s in [-1, 1]`` into calibrated log-odds.

    Uses ``log_odds = beta * atanh(clip(s, -1 + eps, 1 - eps))`` so neutral
    signals (``s = 0.0``) produce ``0.0`` log-odds and extreme signals stay
    strictly finite.
    """
    s = float(signal_value)
    if not math.isfinite(s) or s == 0.0:
        return 0.0
    limit = 1.0 - max(1e-9, float(eps))
    clipped = max(-limit, min(limit, s))
    return float(beta) * math.atanh(clipped)


def build_source_prior_log_potentials(
    trust_signal: float = 0.0,
    *,
    alpha: float = 2.0,
    beta_param: float = 2.0,
    signal_beta: float = DEFAULT_SIGNAL_BETA,
    values: Tuple[float, ...] = DEFAULT_SOURCE_RELIABILITY_VALUES,
) -> Tuple[float, ...]:
    """Compute a Beta-binned log-prior over ``R_d`` shifted in log-odds by ``trust(t)``.

    With ``alpha=2.0, beta_param=2.0`` and ``trust_signal=0.0``, the prior is
    strictly symmetric around ``0.5`` with exact mean ``E[R_d] = 0.50``.
    """
    delta_lo = signal_to_log_odds(trust_signal, beta=signal_beta)
    out: List[float] = []
    for r in values:
        rc = max(1e-6, min(1.0 - 1e-6, float(r)))
        base_log = (alpha - 1.0) * math.log(rc) + (beta_param - 1.0) * math.log(1.0 - rc)
        shifted = base_log + delta_lo * 2.0 * (rc - 0.5)
        out.append(shifted)
    return tuple(out)


def format_belief_tag(
    posterior_prob: Optional[float],
    entropy_bits: Optional[float] = None,
    conflict_score: Optional[float] = None,
    *,
    num_sources: Optional[int] = None,
) -> str:
    """Format a compact calibrated belief tag for LLM synthesis prompts.

    Examples:
    - ``" [p=0.94, low conflict]"``
    - ``" [p=0.50, HIGH CONFLICT, H=1.00]"``
    - ``" [p=0.50, unverified]"``
    """
    if posterior_prob is None:
        return ""
    p = float(posterior_prob)
    h = float(entropy_bits) if entropy_bits is not None else 0.0
    c = float(conflict_score) if conflict_score is not None else 0.0
    if c >= 0.35:
        return f" [p={p:.2f}, HIGH CONFLICT, H={h:.2f}]"
    if c >= 0.15:
        return f" [p={p:.2f}, moderate conflict, H={h:.2f}]"
    if h >= 0.90 and (num_sources is None or num_sources <= 1) and 0.35 <= p <= 0.65:
        return f" [p={p:.2f}, unverified]"
    return f" [p={p:.2f}, low conflict]"


@dataclass
class CompiledRAGFactorGraph:
    """Compiled FactorGraph along with index maps back to RAG edges and sources."""

    graph: FactorGraph
    edge_var_ids: Dict[str, str] = field(default_factory=dict)
    source_var_ids: Dict[str, str] = field(default_factory=dict)
    edge_doc_keys: Dict[str, List[str]] = field(default_factory=dict)
    domain_source_var_ids: Dict[Tuple[str, str], str] = field(default_factory=dict)


def resolve_evidence_map(
    evidence: Optional[Mapping[str, str]],
    compiled: CompiledRAGFactorGraph,
) -> Optional[Dict[str, str]]:
    """Resolve user-supplied counterfactual evidence keys against compiled variable IDs.

    Accepts canonical variable IDs (e.g. ``"edge:relations:42"``,
    ``"vertex:documents:doc_a"``, ``"vertex:documents:doc_a@restaurant"``),
    bare relation edge IDs (``"42"``), source document keys (``"doc_a"``),
    or domain-qualified source keys (``"doc_a@restaurant"``).
    """
    if not evidence:
        return None
    resolved: Dict[str, str] = {}
    for raw_key, raw_state in evidence.items():
        key = str(raw_key)
        state = str(raw_state)
        if key in compiled.graph.variables:
            resolved[key] = state
        elif key in compiled.edge_var_ids:
            resolved[compiled.edge_var_ids[key]] = state
        elif key in compiled.source_var_ids:
            resolved[compiled.source_var_ids[key]] = state
        else:
            cand_edge = fact_var_id(key)
            cand_src = source_var_id(key)
            if cand_edge in compiled.graph.variables:
                resolved[cand_edge] = state
            elif cand_src in compiled.graph.variables:
                resolved[cand_src] = state
            elif "@" in key:
                dk_part, dom_part = key.rsplit("@", 1)
                dsvid = compiled.domain_source_var_ids.get((dk_part, dom_part.strip().lower()))
                if dsvid and dsvid in compiled.graph.variables:
                    resolved[dsvid] = state
                else:
                    raise ValueError(
                        f"Evidence key {raw_key!r} does not match any variable in the compiled "
                        f"FactorGraph."
                    )
            else:
                raise ValueError(
                    f"Evidence key {raw_key!r} does not match any variable in the compiled "
                    f"FactorGraph."
                )
    return resolved


def _normalize_confidence(payload: Mapping[str, Any]) -> float:
    raw = payload.get("confidence", 1.0)
    try:
        c = float(raw)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(c):
        return 1.0
    return max(0.0, min(1.0, c))


def compile_rag_factor_graph(
    edges: Sequence[Edge],
    edge_doc_keys: Mapping[str, Sequence[str]],
    *,
    doc_trust_signals: Optional[Mapping[str, float]] = None,
    edge_trust_signals: Optional[Mapping[str, float]] = None,
    functional_predicates: Optional[Iterable[str]] = None,
    exclusive_predicate_groups: Optional[Sequence[Iterable[str]]] = None,
    ontology_spec: Optional[OntologySpec] = None,
    concept_hierarchy_edges: Optional[Sequence[Edge]] = None,
    concept_association_edges: Optional[Sequence[Edge]] = None,
    entity_concept_edges: Optional[Sequence[Edge]] = None,
    concept_name_to_id: Optional[Mapping[str, str]] = None,
    mutex_epsilon: float = DEFAULT_MUTEX_EPSILON,
    implication_epsilon: float = DEFAULT_IMPLICATION_EPSILON,
    signal_beta: float = DEFAULT_SIGNAL_BETA,
    domain_transfer_graph: Optional[DomainTransferGraph] = None,
    edge_domains: Optional[Mapping[str, str]] = None,
    doc_domain_competence: Optional[Mapping[Tuple[str, str], float]] = None,
    domain_coupling_strength: float = DEFAULT_DOMAIN_COUPLING_STRENGTH,
) -> CompiledRAGFactorGraph:
    """Compile a temporally filtered RAG subgraph (or full space) into a ``FactorGraph``.

    Constructs:
    - Binary fact variables ``X_r`` for every candidate relation edge.
    - K=5 latent source reliability variables ``R_d`` for every contributing
      document ``doc_key`` with Beta-binned priors shifted by live ``trust(t)``.
    - ``SourceReliabilityFactor(R_d, X_r)`` couplings plus calibrated Noisy-OR
      corroboration semantics when multiple independent sources assert a fact.
    - ``AtMostOneMutexFactor`` across competing objects of ``functional_predicates``.
    - ``PairwiseFactor`` soft mutex across ``exclusive_predicate_groups``, soft
      equivalence across opposite-polarity edges on the same triple, soft
      implications across ``is_a`` / ``predicate_signatures``, and soft
      incompatibility across ``disjoint_with`` concept associations.
    """
    fg = FactorGraph()
    compiled = CompiledRAGFactorGraph(graph=fg)

    doc_trust = doc_trust_signals or {}
    edge_trust = edge_trust_signals or {}

    # 1. Merge declarative and persisted ontology rules.
    eff_functional: Set[str] = {
        normalise_predicate(p) for p in (functional_predicates or ()) if p
    }
    eff_exclusive_groups: List[Set[str]] = [
        {normalise_predicate(p) for p in grp if p}
        for grp in (exclusive_predicate_groups or ())
    ]
    if ontology_spec is not None:
        for p in ontology_spec.functional_predicates or ():
            if p:
                eff_functional.add(normalise_predicate(p))
        for grp in ontology_spec.exclusive_predicate_groups or ():
            norm_grp = {normalise_predicate(p) for p in grp if p}
            if len(norm_grp) >= 2:
                eff_exclusive_groups.append(norm_grp)
    eff_exclusive_groups = [g for g in eff_exclusive_groups if len(g) >= 2]

    # Map normalized predicate -> list of exclusive group indices.
    pred_to_excl_groups: Dict[str, Set[int]] = {}
    for g_idx, grp in enumerate(eff_exclusive_groups):
        for p in grp:
            pred_to_excl_groups.setdefault(p, set()).add(g_idx)

    # 2. Create fact variables, latent source variables, and source-to-fact factors.
    unique_edges: List[Edge] = []
    seen_eids: Set[str] = set()
    for e in edges:
        eid = str(e.id)
        if eid in seen_eids:
            continue
        seen_eids.add(eid)
        unique_edges.append(e)

    def _ensure_source_var(doc_key: str) -> str:
        svid = compiled.source_var_ids.get(doc_key)
        if svid is not None:
            return svid
        svid = source_var_id(doc_key)
        trust_val = float(doc_trust.get(doc_key, 0.0))
        prior = build_source_prior_log_potentials(
            trust_signal=trust_val,
            signal_beta=signal_beta,
        )
        fg.add_variable(
            FactorVariable(
                var_id=svid,
                domain=DEFAULT_SOURCE_RELIABILITY_BINS,
                prior_log_potentials=prior,
                domain_values=DEFAULT_SOURCE_RELIABILITY_VALUES,
                kind="source_reliability",
                target_table="documents",
                target_id=doc_key,
                metadata={"doc_key": doc_key},
            )
        )
        compiled.source_var_ids[doc_key] = svid
        return svid

    doc_dom_comp: Dict[Tuple[str, str], float] = {}
    if doc_domain_competence:
        for (dk_k, dom_k), val in doc_domain_competence.items():
            if dk_k and dom_k:
                canon_d = (
                    domain_transfer_graph.resolve_domain(dom_k)
                    if domain_transfer_graph is not None
                    else normalize_domain_name(dom_k)
                )
                doc_dom_comp[(str(dk_k), canon_d)] = float(val)

    doc_domains_seen: Dict[str, Set[str]] = {}

    def _ensure_domain_source_var(doc_key: str, raw_domain: str) -> str:
        assert domain_transfer_graph is not None
        canon_dom = domain_transfer_graph.resolve_domain(raw_domain)
        pair_key = (doc_key, canon_dom)
        existing = compiled.domain_source_var_ids.get(pair_key)
        if existing is not None:
            return existing
        dsvid = domain_source_var_id(doc_key, canon_dom)
        stakes = domain_transfer_graph.get_stakes(canon_dom)
        if pair_key in doc_dom_comp:
            prior_sig = doc_dom_comp[pair_key]
        else:
            # Preserve symmetric high-entropy prior on unseen domains; only negative
            # baseline integrity pulls prior downward so positive integrity never
            # spoofs reliability on unseen high-stakes disjoint domains.
            raw_base = float(doc_trust.get(doc_key, 0.0))
            prior_sig = min(0.0, raw_base)
        prior = build_source_prior_log_potentials(
            trust_signal=prior_sig,
            signal_beta=signal_beta,
        )
        fg.add_variable(
            FactorVariable(
                var_id=dsvid,
                domain=DEFAULT_SOURCE_RELIABILITY_BINS,
                prior_log_potentials=prior,
                domain_values=DEFAULT_SOURCE_RELIABILITY_VALUES,
                kind="source_reliability",
                target_table="documents",
                target_id=f"{doc_key}@{canon_dom}",
                metadata={"doc_key": doc_key, "domain": canon_dom, "stakes": stakes},
            )
        )
        compiled.domain_source_var_ids[pair_key] = dsvid
        doc_domains_seen.setdefault(doc_key, set()).add(canon_dom)
        return dsvid

    def _resolve_edge_domain(eid_str: str, edge_payload: Mapping[str, Any]) -> Optional[str]:
        if domain_transfer_graph is None:
            return None
        raw_d: Optional[Any] = None
        if edge_domains is not None and eid_str in edge_domains:
            raw_d = edge_domains[eid_str]
        if raw_d is None:
            raw_d = edge_payload.get("domain") or edge_payload.get("context")
        if isinstance(raw_d, str) and raw_d.strip():
            return domain_transfer_graph.resolve_domain(raw_d)
        return None

    pos_by_subj_pred: Dict[Tuple[str, str], List[Edge]] = {}
    pos_by_pair: Dict[Tuple[str, str], List[Edge]] = {}
    pos_by_triple: Dict[Tuple[str, str, str], List[Edge]] = {}
    neg_by_triple: Dict[Tuple[str, str, str], List[Edge]] = {}

    for edge in unique_edges:
        eid = str(edge.id)
        payload = edge.payload if isinstance(edge.payload, dict) else {}
        norm_pred = normalise_predicate(edge.relation_type)
        negated = bool(payload.get("negated", False))
        conf = _normalize_confidence(payload)
        raw_docs = edge_doc_keys.get(eid) or ()
        doc_keys = sorted({str(dk) for dk in raw_docs if dk})
        compiled.edge_doc_keys[eid] = doc_keys

        fvid = fact_var_id(eid)
        fg.add_variable(
            FactorVariable(
                var_id=fvid,
                domain=("false", "true"),
                domain_values=(0.0, 1.0),
                kind="fact",
                target_table="relations",
                target_id=eid,
                metadata={
                    "from_id": str(edge.from_id),
                    "to_id": str(edge.to_id),
                    "relation_type": edge.relation_type,
                    "negated": negated,
                    "num_sources": len(doc_keys),
                },
            )
        )
        compiled.edge_var_ids[eid] = fvid

        # Optional live Continuous-Time trust(t) signal directly on the relation edge.
        e_trust = float(edge_trust.get(eid, 0.0))
        if abs(e_trust) > 1e-6:
            fg.add_factor(
                UnaryPotentialFactor.from_log_odds(
                    fvid,
                    signal_to_log_odds(e_trust, beta=signal_beta),
                    metadata={"kind": "edge_trust_signal"},
                )
            )

        # Source-to-fact couplings with Noisy-OR corroboration semantics for m >= 2 sources.
        edge_dom = _resolve_edge_domain(eid, payload)
        m_src = len(doc_keys)
        if m_src == 1:
            svid = (
                _ensure_domain_source_var(doc_keys[0], edge_dom)
                if edge_dom is not None
                else _ensure_source_var(doc_keys[0])
            )
            fg.add_factor(
                SourceReliabilityFactor(
                    source_var_id=svid,
                    fact_var_id=fvid,
                    confidence=conf,
                    weight=1.0,
                    negated=negated,
                )
            )
        elif m_src >= 2:
            # Sublinear per-source weight prevents log-odds explosion on high-corroboration
            # facts while preserving bidirectional explaining-away into every contributing R_d.
            per_src_w = min(1.0, math.sqrt(2.0 / float(m_src)))
            for dk in doc_keys:
                svid = (
                    _ensure_domain_source_var(dk, edge_dom)
                    if edge_dom is not None
                    else _ensure_source_var(dk)
                )
                fg.add_factor(
                    SourceReliabilityFactor(
                        source_var_id=svid,
                        fact_var_id=fvid,
                        confidence=conf,
                        weight=per_src_w,
                        negated=negated,
                    )
                )
            # Calibrated Noisy-OR independent-source corroboration factor:
            # P_noisy_or(m) = 1 - (1 - 0.5 * conf)^m, capped below 1.0.
            p_corr = min(0.96, max(0.5, 1.0 - ((1.0 - 0.5 * conf) ** m_src)))
            p_target = (1.0 - p_corr) if negated else p_corr
            fg.add_factor(
                UnaryPotentialFactor.from_probability(
                    fvid,
                    p_target,
                    metadata={"kind": "noisy_or_corroboration", "num_sources": m_src},
                )
            )

        triple_key = (str(edge.from_id), norm_pred, str(edge.to_id))
        if negated:
            neg_by_triple.setdefault(triple_key, []).append(edge)
        else:
            pos_by_triple.setdefault(triple_key, []).append(edge)
            if norm_pred in eff_functional:
                pos_by_subj_pred.setdefault((str(edge.from_id), norm_pred), []).append(edge)
            if norm_pred in pred_to_excl_groups:
                pos_by_pair.setdefault((str(edge.from_id), str(edge.to_id)), []).append(edge)

    # 3. Functional predicate AtMostOneMutexFactor (linear-time O(m)).
    for (_subj_id, norm_pred), group in pos_by_subj_pred.items():
        if len(group) >= 2:
            fg.add_factor(
                AtMostOneMutexFactor(
                    var_ids=[compiled.edge_var_ids[str(e.id)] for e in group],
                    epsilon=mutex_epsilon,
                    metadata={"kind": "functional_predicate", "predicate": norm_pred},
                )
            )

    # 4. Exclusive predicate groups PairwiseFactor soft mutex.
    seen_excl_pairs: Set[Tuple[str, str]] = set()
    for (_subj_id, _obj_id), pair_edges in pos_by_pair.items():
        if len(pair_edges) < 2:
            continue
        for i in range(len(pair_edges)):
            e1 = pair_edges[i]
            p1 = normalise_predicate(e1.relation_type)
            g1 = pred_to_excl_groups.get(p1, set())
            for j in range(i + 1, len(pair_edges)):
                e2 = pair_edges[j]
                p2 = normalise_predicate(e2.relation_type)
                if p1 == p2:
                    continue
                g2 = pred_to_excl_groups.get(p2, set())
                if not (g1 & g2):
                    continue
                v1 = compiled.edge_var_ids[str(e1.id)]
                v2 = compiled.edge_var_ids[str(e2.id)]
                pair_key = (v1, v2) if v1 < v2 else (v2, v1)
                if pair_key in seen_excl_pairs:
                    continue
                seen_excl_pairs.add(pair_key)
                fg.add_factor(
                    PairwiseFactor.soft_mutex(
                        v1,
                        v2,
                        epsilon=mutex_epsilon,
                        metadata={"kind": "exclusive_predicate_group", "predicates": [p1, p2]},
                    )
                )

    # 5. Opposite-polarity equivalence coupling on identical (subject, predicate, object).
    for triple_key, pos_list in pos_by_triple.items():
        neg_list = neg_by_triple.get(triple_key)
        if not neg_list:
            continue
        for ep in pos_list:
            vp = compiled.edge_var_ids[str(ep.id)]
            for en in neg_list:
                vn = compiled.edge_var_ids[str(en.id)]
                if vp == vn:
                    continue
                fg.add_factor(
                    PairwiseFactor.soft_equivalence(
                        vp,
                        vn,
                        epsilon=mutex_epsilon,
                        metadata={"kind": "opposite_polarity"},
                    )
                )

    # 6. Ontology & Concept constraints (is_a implications, disjoint_with mutexes, signatures).
    has_concept_inputs = bool(
        entity_concept_edges
        or concept_hierarchy_edges
        or concept_association_edges
        or (ontology_spec is not None and ontology_spec.predicate_signatures)
    )
    if has_concept_inputs:
        _attach_ontology_and_concept_factors(
            fg=fg,
            compiled=compiled,
            edges=unique_edges,
            ontology_spec=ontology_spec,
            concept_hierarchy_edges=concept_hierarchy_edges or (),
            concept_association_edges=concept_association_edges or (),
            entity_concept_edges=entity_concept_edges or (),
            concept_name_to_id=concept_name_to_id or {},
            mutex_epsilon=mutex_epsilon,
            implication_epsilon=implication_epsilon,
        )

    # 7. Opt-in cross-domain reliability coupling PairwiseFactor(R_{d, dom1}, R_{d, dom2}).
    # Strictly omits any factor edge when affinity == 0.0 (including hard disjoint_with barriers).
    if domain_transfer_graph is not None and doc_domains_seen:
        for dk, dom_set in sorted(doc_domains_seen.items()):
            sorted_doms = sorted(dom_set)
            if len(sorted_doms) < 2:
                continue
            for i in range(len(sorted_doms)):
                d1 = sorted_doms[i]
                for j in range(i + 1, len(sorted_doms)):
                    d2 = sorted_doms[j]
                    a12 = domain_transfer_graph.affinity(d1, d2).affinity
                    a21 = domain_transfer_graph.affinity(d2, d1).affinity
                    eff_aff = 0.5 * (a12 + a21) if (a12 > 0.0 and a21 > 0.0) else max(a12, a21)
                    if eff_aff <= 0.0:
                        continue
                    v1 = compiled.domain_source_var_ids[(dk, d1)]
                    v2 = compiled.domain_source_var_ids[(dk, d2)]
                    fg.add_factor(
                        PairwiseFactor(
                            var_i=v1,
                            var_j=v2,
                            log_table=build_domain_coupling_log_table(
                                eff_aff,
                                coupling_strength=domain_coupling_strength,
                            ),
                            metadata={
                                "kind": "domain_reliability_transfer",
                                "doc_key": dk,
                                "domains": [d1, d2],
                                "affinity": eff_aff,
                            },
                        )
                    )

    return compiled


def _attach_ontology_and_concept_factors(
    *,
    fg: FactorGraph,
    compiled: CompiledRAGFactorGraph,
    edges: Sequence[Edge],
    ontology_spec: Optional[OntologySpec],
    concept_hierarchy_edges: Sequence[Edge],
    concept_association_edges: Sequence[Edge],
    entity_concept_edges: Sequence[Edge],
    concept_name_to_id: Mapping[str, str],
    mutex_epsilon: float,
    implication_epsilon: float,
) -> None:
    """Attach concept hierarchy (``is_a``), ``disjoint_with``, and signature factors."""
    relevant_entities: Set[str] = set()
    for e in edges:
        relevant_entities.add(str(e.from_id))
        relevant_entities.add(str(e.to_id))

    def _ensure_grounding_var(entity_id: str, concept_id: str) -> str:
        vid = concept_grounding_var_id(entity_id, concept_id)
        if vid not in fg.variables:
            fg.add_variable(
                FactorVariable(
                    var_id=vid,
                    domain=("false", "true"),
                    domain_values=(0.0, 1.0),
                    kind="concept_grounding",
                    target_table="entity_concepts",
                    target_id=f"{entity_id}:{concept_id}",
                    metadata={"entity_id": entity_id, "concept_id": concept_id},
                )
            )
        return vid

    entity_to_concepts: Dict[str, Set[str]] = {}
    for g_edge in entity_concept_edges:
        ent_id = str(g_edge.from_id)
        if relevant_entities and ent_id not in relevant_entities:
            continue
        con_id = str(g_edge.to_id)
        payload = g_edge.payload if isinstance(g_edge.payload, dict) else {}
        if payload.get("dormant_since") or payload.get("superseded_by"):
            continue
        conf = _normalize_confidence(payload)
        vid = _ensure_grounding_var(ent_id, con_id)
        entity_to_concepts.setdefault(ent_id, set()).add(con_id)
        # Grounding confidence in (0, 1] injects positive evidence into membership variable.
        p_ground = max(0.55, min(0.95, 0.5 + 0.45 * conf))
        fg.add_factor(
            UnaryPotentialFactor.from_probability(
                vid,
                p_ground,
                metadata={"kind": "entity_concept_grounding"},
            )
        )

    # Collect is_a parent links and disjoint_with pairs over concept IDs.
    isa_links: List[Tuple[str, str]] = []
    for h_edge in concept_hierarchy_edges:
        if str(h_edge.relation_type).strip().lower() == "is_a":
            isa_links.append((str(h_edge.from_id), str(h_edge.to_id)))

    disjoint_pairs: List[Tuple[str, str]] = []
    seen_disj: Set[Tuple[str, str]] = set()
    for a_edge in concept_association_edges:
        if str(a_edge.relation_type).strip().lower() == "disjoint_with":
            c1, c2 = str(a_edge.from_id), str(a_edge.to_id)
            if c1 == c2:
                continue
            key = (c1, c2) if c1 < c2 else (c2, c1)
            if key not in seen_disj:
                seen_disj.add(key)
                disjoint_pairs.append(key)

    # Expand predicate signature domain/range targets onto grounded entities.
    norm_name_to_id = {k.strip().lower(): str(v) for k, v in concept_name_to_id.items() if k}
    sigs = ontology_spec.predicate_signatures if ontology_spec is not None else {}
    if sigs:
        norm_sigs = {normalise_predicate(k): sig for k, sig in sigs.items()}
        for edge in edges:
            payload = edge.payload if isinstance(edge.payload, dict) else {}
            if payload.get("negated"):
                continue
            sig = norm_sigs.get(normalise_predicate(edge.relation_type))
            if sig is None:
                continue
            fvid = compiled.edge_var_ids[str(edge.id)]
            if sig.domain_concept:
                dom_cid = norm_name_to_id.get(sig.domain_concept.strip().lower())
                subj_id = str(edge.from_id)
                if dom_cid and subj_id in entity_to_concepts:
                    gvid = _ensure_grounding_var(subj_id, dom_cid)
                    entity_to_concepts[subj_id].add(dom_cid)
                    fg.add_factor(
                        PairwiseFactor.soft_implication(
                            fvid,
                            gvid,
                            epsilon=implication_epsilon,
                            metadata={"kind": "signature_domain"},
                        )
                    )
            if sig.range_concept:
                rng_cid = norm_name_to_id.get(sig.range_concept.strip().lower())
                obj_id = str(edge.to_id)
                if rng_cid and obj_id in entity_to_concepts:
                    gvid = _ensure_grounding_var(obj_id, rng_cid)
                    entity_to_concepts[obj_id].add(rng_cid)
                    fg.add_factor(
                        PairwiseFactor.soft_implication(
                            fvid,
                            gvid,
                            epsilon=implication_epsilon,
                            metadata={"kind": "signature_range"},
                        )
                    )

    # Propagate is_a soft implications across each entity's grounded concepts.
    seen_isa_factors: Set[Tuple[str, str]] = set()
    for ent_id, cset in list(entity_to_concepts.items()):
        # Iterate until closure on hierarchy edges touching this entity.
        changed = True
        while changed:
            changed = False
            for child_cid, parent_cid in isa_links:
                if child_cid in cset:
                    v_child = _ensure_grounding_var(ent_id, child_cid)
                    v_parent = _ensure_grounding_var(ent_id, parent_cid)
                    if parent_cid not in cset:
                        cset.add(parent_cid)
                        changed = True
                    fkey = (v_child, v_parent)
                    if fkey not in seen_isa_factors:
                        seen_isa_factors.add(fkey)
                        fg.add_factor(
                            PairwiseFactor.soft_implication(
                                v_child,
                                v_parent,
                                epsilon=implication_epsilon,
                                metadata={"kind": "concept_is_a"},
                            )
                        )

    # Attach disjoint_with soft incompatibility factors wherever an entity touches both sides.
    seen_disj_factors: Set[Tuple[str, str]] = set()
    for ent_id, cset in entity_to_concepts.items():
        for c1, c2 in disjoint_pairs:
            if c1 in cset and c2 in cset:
                v1 = _ensure_grounding_var(ent_id, c1)
                v2 = _ensure_grounding_var(ent_id, c2)
                fkey = (v1, v2) if v1 < v2 else (v2, v1)
                if fkey not in seen_disj_factors:
                    seen_disj_factors.add(fkey)
                    fg.add_factor(
                        PairwiseFactor.soft_mutex(
                            v1,
                            v2,
                            epsilon=mutex_epsilon,
                            metadata={"kind": "concept_disjoint_with"},
                        )
                    )


__all__ = [
    "DEFAULT_DOMAIN_COUPLING_STRENGTH",
    "DEFAULT_IMPLICATION_EPSILON",
    "DEFAULT_MUTEX_EPSILON",
    "DEFAULT_SIGNAL_BETA",
    "DEFAULT_SOURCE_RELIABILITY_BINS",
    "DEFAULT_SOURCE_RELIABILITY_VALUES",
    "AtMostOneMutexFactor",
    "BeliefResult",
    "CompiledRAGFactorGraph",
    "Factor",
    "FactorGraph",
    "FactorVariable",
    "NoisyOrFactor",
    "PairwiseFactor",
    "SolveReport",
    "SourceReliabilityFactor",
    "UnaryPotentialFactor",
    "build_domain_coupling_log_table",
    "build_source_prior_log_potentials",
    "compile_rag_factor_graph",
    "concept_grounding_var_id",
    "domain_source_var_id",
    "fact_var_id",
    "format_belief_tag",
    "parse_domain_source_var_id",
    "parse_fact_edge_id",
    "parse_source_doc_key",
    "resolve_evidence_map",
    "signal_to_log_odds",
    "solve_factor_graph",
    "source_var_id",
]
