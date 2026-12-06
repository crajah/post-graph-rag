"""Multi-year SEC 10-K Signals evaluation for post-graph-rag>=1.25.0 + post-graph>=1.19.0.

Runs 4 deep evaluations against real PostgreSQL 18 and local Ollama
(qwen3-8b-nothink + nomic-embed-text) over real Boeing 10-K filings
(FY2006, FY2020, FY2024) in ``evaluation/sec_boeing/``:
  A. Hub-bleed & RipplePolicy tuning ablation (max_hops, degree_damping, embedding_sim)
  B. Concept-layer signal propagation (concept_hierarchy + entity_concepts + retrieval)
  C. Direct relation-level signal modulation & stale-filing min_signal suppression
  D. Persisted SignalSpec round-trip + end-to-end synthesis shift

All database access goes strictly through post-graph-rag and post-graph APIs.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from post_graph import SignalSpec

from post_graph_rag import GraphRAG, QueryParam, RAGConfig
from post_graph_rag.models import Concept
from post_graph_rag.signals import build_rag_ripple_policy

REPO_ROOT = Path(__file__).resolve().parent.parent
BOEING_DIR = REPO_ROOT / "evaluation" / "sec_boeing"
REPORTS_DIR = REPO_ROOT / "reports"

MODEL_NAME = "qwen3-8b-nothink"
EMBED_MODEL = "nomic-embed-text"
EMBED_DIM = 768
API_BASE = "http://localhost:11434/v1"
DB_URI = "postgresql://localhost:5432/postgres"

# Real SEC 10-K excerpts spanning 3 distinct corporate eras (FY2006, FY2020, FY2024)
FILING_SPECS: List[Tuple[str, str, str, int]] = [
    ("01_Boeing_10K_FY2006.txt", "fy2006", "2006-12-31", 1500),
    ("04_Boeing_10K_FY2020.txt", "fy2020", "2020-12-31", 1500),
    ("05_Boeing_10K_FY2024.txt", "fy2024", "2024-12-31", 1500),
]

FRESHNESS_QUERIES: List[str] = [
    "What are Boeing's primary commercial aircraft operational disruptions, regulatory actions, and financial headwinds?",
    "How did safety groundings, quality control, and labor or contract issues affect Boeing's revenue and earnings?",
    "What developments affected Boeing Commercial Airplanes and Defense, Space & Security performance?",
]


def load_filing_excerpt(filename: str, max_chars: int) -> str:
    """Load a paragraph-bounded real excerpt from a Boeing 10-K file."""
    text = (BOEING_DIR / filename).read_text(encoding="utf-8")
    if len(text) <= max_chars:
        return text.strip()
    cut = text[:max_chars]
    last_nl = cut.rfind("\n")
    if last_nl > max_chars // 2:
        cut = cut[:last_nl]
    return cut.strip()


def build_config(
    realm: str,
    *,
    enable_signals: bool = True,
    use_concepts: bool = False,
    on_usage=None,
) -> RAGConfig:
    return RAGConfig(
        api_base=API_BASE,
        api_key="ollama",
        model=MODEL_NAME,
        embedding_model=EMBED_MODEL,
        embedding_dim=EMBED_DIM,
        db_uri=DB_URI,
        realm=realm,
        schema_per_realm=True,
        pool_min_size=2,
        pool_max_size=6,
        gleaning_passes=0,
        max_concurrent_chunks=1,
        chunk_chars=2200,
        enable_signals=enable_signals,
        signal_scope="space",
        use_concepts=use_concepts,
        on_usage=on_usage,
    )


async def run_boeing_eval(
    reuse_realm: Optional[str] = None, keep_realm: bool = False
) -> Dict[str, Any]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    realm = reuse_realm or f"eval_boeing_sig_{run_id}"
    usage_totals = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "embedding_calls": 0}

    def on_usage(ev: Any) -> None:
        usage_totals["calls"] += 1
        usage_totals["prompt_tokens"] += int(getattr(ev, "prompt_tokens", 0) or 0)
        usage_totals["completion_tokens"] += int(getattr(ev, "completion_tokens", 0) or 0)
        if getattr(ev, "op", "") == "embedding":
            usage_totals["embedding_calls"] += 1

    print(f"=== Starting Boeing 10-K Signals Eval in realm={realm} (reuse={bool(reuse_realm)}) ===")
    rag = GraphRAG(build_config(realm, enable_signals=True, on_usage=on_usage))
    await rag.initialize()

    results: Dict[str, Any] = {
        "realm": realm,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME,
        "embedding_model": EMBED_MODEL,
        "embedding_dim": EMBED_DIM,
        "filings": [],
        "graph_stats": {},
        "experiments": {},
    }

    try:
        # ------------------------------------------------------------------
        # Stage 0: Index real multi-year Boeing 10-K excerpts
        # ------------------------------------------------------------------
        t_idx_start = time.perf_counter()
        if not reuse_realm:
            for filename, era, filing_date, max_chars in FILING_SPECS:
                excerpt = load_filing_excerpt(filename, max_chars)
                t0 = time.perf_counter()
                res = await rag.index_document(
                    excerpt,
                    metadata={
                        "source": f"evaluation/sec_boeing/{filename}",
                        "document": filename,
                        "category": era,
                        "filing_date": filing_date,
                    },
                    space="boeing",
                )
                dt = time.perf_counter() - t0
                print(
                    f"Indexed {filename} ({era}, {len(excerpt)} chars) in {dt:.1f}s: "
                    f"entities={res.get('entities_extracted')}"
                )
                results["filings"].append({
                    "file": filename,
                    "era": era,
                    "filing_date": filing_date,
                    "chars": len(excerpt),
                    "index_seconds": round(dt, 2),
                    "entities_extracted": res.get("entities_extracted"),
                })
            total_idx_s = time.perf_counter() - t_idx_start
        else:
            total_idx_s = 0.0
            for filename, era, filing_date, max_chars in FILING_SPECS:
                excerpt = load_filing_excerpt(filename, max_chars)
                results["filings"].append({
                    "file": filename,
                    "era": era,
                    "filing_date": filing_date,
                    "chars": len(excerpt),
                })

        # Inspect graph strictly via post-graph APIs
        entities = await rag.store.client.get_vertices("entities", realm, space="boeing")
        relations = await rag.store.client.get_edges("relations", realm, space="boeing")
        docs = await rag.store.client.get_vertices("documents", realm, space="boeing")
        mentions = await rag.store.client.get_edges("doc_mentions", realm, space="boeing")

        doc_era_by_id = {
            str(d.id): str(d.payload.get("category") or "")
            for d in docs
        }
        entity_eras: Dict[str, Set[str]] = defaultdict(set)
        for m in mentions:
            era = doc_era_by_id.get(str(m.from_id))
            if era:
                entity_eras[str(m.to_id)].add(era)

        degree_map: Dict[str, int] = defaultdict(int)
        for e in relations:
            degree_map[str(e.from_id)] += 1
            degree_map[str(e.to_id)] += 1

        ent_by_id = {str(v.id): v for v in entities}
        fy2024_only_ids = {eid for eid, eras in entity_eras.items() if eras == {"fy2024"}}
        fy2020_only_ids = {eid for eid, eras in entity_eras.items() if eras == {"fy2020"}}
        fy2006_only_ids = {eid for eid, eras in entity_eras.items() if eras == {"fy2006"}}
        shared_hub_ids = {eid for eid, eras in entity_eras.items() if len(eras) >= 2}

        top_hubs = sorted(
            [(degree_map[str(v.id)], v.payload.get("name"), sorted(entity_eras.get(str(v.id), set())))
             for v in entities],
            key=lambda x: x[0],
            reverse=True,
        )[:6]

        results["graph_stats"] = {
            "entities": len(entities),
            "relations": len(relations),
            "fy2024_exclusive_entities": len(fy2024_only_ids),
            "fy2020_exclusive_entities": len(fy2020_only_ids),
            "fy2006_exclusive_entities": len(fy2006_only_ids),
            "multi_era_bridge_hubs": len(shared_hub_ids),
            "top_hubs": [{"name": n, "degree": d, "eras": er} for d, n, er in top_hubs],
            "total_index_seconds": round(total_idx_s, 2),
        }
        print(
            f"Graph built: {len(entities)} entities, {len(relations)} relations "
            f"(fy2024_only={len(fy2024_only_ids)}, fy2020_only={len(fy2020_only_ids)}, "
            f"fy2006_only={len(fy2006_only_ids)}, bridges={len(shared_hub_ids)})"
        )
        print("Top hubs:", top_hubs[:4])

        # ------------------------------------------------------------------
        # Experiment A: Hub-Bleed & RipplePolicy Tuning Ablation
        # ------------------------------------------------------------------
        print("\n=== Experiment A: Hub-Bleed & RipplePolicy Tuning Ablation ===")
        fy24_ranked = sorted(
            [(degree_map[i], ent_by_id[i]) for i in fy2024_only_ids if i in ent_by_id],
            key=lambda x: x[0],
            reverse=True,
        )
        fy06_ranked = sorted(
            [(degree_map[i], ent_by_id[i]) for i in fy2006_only_ids if i in ent_by_id],
            key=lambda x: x[0],
            reverse=True,
        )
        seed_24 = fy24_ranked[0][1] if fy24_ranked else entities[0]
        seed_06 = fy06_ranked[0][1] if fy06_ranked else entities[-1]

        # Identify top multi-era bridge hub (e.g. "Boeing") for hub-exclusion ablation
        bridge_hub_ids = [
            str(v.id)
            for v in sorted(entities, key=lambda x: degree_map[str(x.id)], reverse=True)
            if str(v.id) in shared_hub_ids
        ][:1]

        policy_variants = [
            ("hops2_no_damping", dict(max_hops=2, hop_decay=0.5, degree_damping=False, use_embedding_similarity=False)),
            ("hops2_degree_damping", dict(max_hops=2, hop_decay=0.5, degree_damping=True, use_embedding_similarity=False)),
            ("hops2_damp_plus_embedding", dict(max_hops=2, hop_decay=0.5, degree_damping=True, use_embedding_similarity=True)),
            ("hops2_hub_excluded", dict(max_hops=2, hop_decay=0.5, degree_damping=True, exclude_entity_ids=bridge_hub_ids)),
            ("hops1_degree_damping", dict(max_hops=1, hop_decay=0.5, degree_damping=True, use_embedding_similarity=False)),
        ]

        ablation_rows = []
        for pname, pkwargs in policy_variants:
            ch_name = f"ablate_{pname}"
            pol = build_rag_ripple_policy(kind="entity", scope="space", **pkwargs)
            spec = SignalSpec(
                name=ch_name,
                half_life_seconds=90.0 * 86400.0,
                squash="tanh",
                policy=pol,
                description=f"Ablation channel for {pname}",
            )
            rag.register_signal_spec(spec)
            r_pos = await rag.emit_entity_signal(str(seed_24.id), ch_name, 1.0, spec=spec, propagate=True, space="boeing")
            r_neg = await rag.emit_entity_signal(str(seed_06.id), ch_name, -1.0, spec=spec, propagate=True, space="boeing")

            top_all = await rag.get_top_entities_by_signal(ch_name, limit=200, space="boeing")
            vmap = {str(v.id): val for v, val in top_all}

            fy24_nonseed = [vmap.get(i, 0.0) for i in fy2024_only_ids if i != str(seed_24.id)]
            fy06_nonseed = [vmap.get(i, 0.0) for i in fy2006_only_ids if i != str(seed_06.id)]
            fy24_reached = [x for x in fy24_nonseed if abs(x) > 1e-6]
            fy06_reached = [x for x in fy06_nonseed if abs(x) > 1e-6]

            fy24_mean = statistics.mean(fy24_reached) if fy24_reached else 0.0
            fy06_mean = statistics.mean(fy06_reached) if fy06_reached else 0.0
            wrong_sign_24 = sum(1 for x in fy24_reached if x < 0.0)
            wrong_sign_06 = sum(1 for x in fy06_reached if x > 0.0)
            total_reached = len(fy24_reached) + len(fy06_reached)
            bleed_rate = (wrong_sign_24 + wrong_sign_06) / total_reached if total_reached else 0.0

            ablation_rows.append({
                "policy": pname,
                "nodes_touched_pos": r_pos.nodes_updated,
                "nodes_touched_neg": r_neg.nodes_updated,
                "fy2024_reached": len(fy24_reached),
                "fy2024_mean_signal": round(fy24_mean, 4),
                "fy2006_reached": len(fy06_reached),
                "fy2006_mean_signal": round(fy06_mean, 4),
                "separation_gap": round(fy24_mean - fy06_mean, 4),
                "cross_era_bleed_count": wrong_sign_24 + wrong_sign_06,
                "cross_era_bleed_rate": round(bleed_rate, 3),
            })

            # Retract cleanly
            await rag.clear_entity_signal(str(seed_24.id), ch_name, spec=spec, propagate=True, space="boeing")
            await rag.clear_entity_signal(str(seed_06.id), ch_name, spec=spec, propagate=True, space="boeing")

        results["experiments"]["expA_hub_bleed_ablation"] = {
            "seed_fy2024": seed_24.payload.get("name"),
            "seed_fy2006": seed_06.payload.get("name"),
            "policies": ablation_rows,
        }
        for row in ablation_rows:
            print(
                f"  {row['policy']:28s} | sep_gap={row['separation_gap']:+.4f} | "
                f"fy24_mean={row['fy2024_mean_signal']:+.4f} (n={row['fy2024_reached']}) | "
                f"fy06_mean={row['fy2006_mean_signal']:+.4f} (n={row['fy2006_reached']}) | "
                f"bleed={row['cross_era_bleed_count']}"
            )

        # ------------------------------------------------------------------
        # Experiment B: Concept-Layer Signal Propagation & Concept-Aware Retrieval
        # ------------------------------------------------------------------
        print("\n=== Experiment B: Concept-Layer Signal Propagation ===")
        c_root = await rag.upsert_concept(
            Concept(
                name="Operational and Regulatory Risk",
                description="Enterprise risks affecting Boeing aircraft certification, production, and compliance.",
                kind="theme",
            ),
            space="boeing",
        )
        c_safety = await rag.upsert_concept(
            Concept(
                name="Aviation Safety and FAA Oversight",
                description="FAA aircraft groundings, 737-9 door plug inspections, and 737 MAX certification delays.",
                kind="theme",
            ),
            space="boeing",
        )
        c_labor = await rag.upsert_concept(
            Concept(
                name="Labor and Production Disruption",
                description="Work stoppages such as IAM 751 strikes, factory delays, and supplier bottlenecks.",
                kind="theme",
            ),
            space="boeing",
        )
        c_legacy = await rag.upsert_concept(
            Concept(
                name="Legacy Defense and Divestiture Portfolio",
                description="Historical 2006 era programs such as Rocketdyne divestiture and AEW&C development.",
                kind="theme",
            ),
            space="boeing",
        )

        await rag.link_concepts(c_safety.name, c_root.name, "is_a", confidence=0.95, space="boeing")
        await rag.link_concepts(c_labor.name, c_root.name, "is_a", confidence=0.90, space="boeing")
        await rag.link_concepts(
            c_safety.name,
            c_labor.name,
            "relates_to",
            confidence=0.75,
            rationale="FAA safety inspections and quality slowdowns compound factory and labor disruptions.",
            space="boeing",
        )

        # Ground real extracted Boeing entities to the concepts
        safety_grounded = []
        labor_grounded = []
        legacy_grounded = []
        for v in entities:
            name = str(v.payload.get("name", ""))
            low = name.lower()
            if any(k in low for k in ("faa", "federal aviation", "737", "alaska", "max", "777x")):
                await rag.ground_entity_to_concept(str(v.id), c_safety.name, confidence=0.9, space="boeing")
                safety_grounded.append(v)
            elif any(k in low for k in ("iam", "751", "strike", "work stoppage", "supplier", "bds")):
                await rag.ground_entity_to_concept(str(v.id), c_labor.name, confidence=0.85, space="boeing")
                labor_grounded.append(v)
            elif str(v.id) in fy2006_only_ids and len(legacy_grounded) < 4:
                await rag.ground_entity_to_concept(str(v.id), c_legacy.name, confidence=0.9, space="boeing")
                legacy_grounded.append(v)

        risk_spec = SignalSpec(
            name="risk_alert",
            half_life_seconds=30.0 * 86400.0,
            squash="tanh",
            policy=build_rag_ripple_policy(kind="concept", scope="space", max_hops=2, hop_decay=0.6),
            description="Risk alert signal propagating across concept hierarchy and grounded entities.",
        )
        rag.register_signal_spec(risk_spec)
        c_receipt = await rag.emit_concept_signal(
            c_safety.name, "risk_alert", 1.0, spec=risk_spec, propagate=True, space="boeing"
        )
        top_concepts = await rag.get_top_concepts_by_signal("risk_alert", limit=10, space="boeing")
        top_ents_from_concept = await rag.get_top_entities_by_signal("risk_alert", limit=30, space="boeing")

        concept_vals = {v.payload.get("name"): round(val, 4) for v, val in top_concepts}
        ent_risk_vals = {str(v.id): val for v, val in top_ents_from_concept}
        safety_ent_reached = [ent_risk_vals[str(v.id)] for v in safety_grounded if str(v.id) in ent_risk_vals]
        legacy_ent_leakage = max((abs(ent_risk_vals.get(str(v.id), 0.0)) for v in legacy_grounded), default=0.0)

        # Verify concept-aware retrieval attaches signals and ranks the alerted concept first
        c_query_res = await rag.query_data(
            "What regulatory, safety, or operational risks affect Boeing commercial aircraft?",
            QueryParam(
                mode="mix",
                top_k=6,
                space="boeing",
                use_concepts=True,
                signal_channel="risk_alert",
                signal_weight=0.6,
                include_signals_in_context=True,
            ),
        )
        ret_concepts = c_query_res["data"].get("concepts", [])
        top_ret_concept = ret_concepts[0]["name"] if ret_concepts else None
        ret_concepts_with_sig = sum(1 for c in ret_concepts if c.get("signals"))

        expB_summary = {
            "concept_nodes_updated": c_receipt.nodes_updated,
            "concept_signals": concept_vals,
            "legacy_concept_leakage": concept_vals.get(c_legacy.name, 0.0),
            "safety_entities_grounded": len(safety_grounded),
            "safety_entities_rippled": len(safety_ent_reached),
            "safety_entities_mean_signal": round(statistics.mean(safety_ent_reached), 4) if safety_ent_reached else 0.0,
            "legacy_entities_leakage": round(legacy_ent_leakage, 6),
            "retrieved_concepts_count": len(ret_concepts),
            "top_retrieved_concept": top_ret_concept,
            "retrieved_concepts_with_signal_tags": ret_concepts_with_sig,
        }
        results["experiments"]["expB_concept_signal_propagation"] = expB_summary
        print(
            f"Exp B: concepts={concept_vals}, safety_ents_rippled={len(safety_ent_reached)}/{len(safety_grounded)} "
            f"(mean={expB_summary['safety_entities_mean_signal']}), legacy_leak={legacy_ent_leakage}, "
            f"top_retrieved_concept={top_ret_concept}"
        )

        # ------------------------------------------------------------------
        # Experiment C: Direct Relation-Level Signal Modulation & Stale Filing Suppression
        # ------------------------------------------------------------------
        print("\n=== Experiment C: Relation-Level Signal Modulation & Freshness Filtering ===")
        # Classify real relations by endpoint era provenance
        fy24_edge_ids: Set[str] = set()
        fy06_edge_ids: Set[str] = set()
        for e in relations:
            u_eras = entity_eras.get(str(e.from_id), set())
            v_eras = entity_eras.get(str(e.to_id), set())
            union_eras = u_eras | v_eras
            if "fy2024" in union_eras and "fy2006" not in union_eras:
                fy24_edge_ids.add(str(e.id))
            elif "fy2006" in union_eras and "fy2024" not in union_eras and "fy2020" not in union_eras:
                fy06_edge_ids.add(str(e.id))

        fresh_spec = SignalSpec(
            name="filing_freshness",
            half_life_seconds=180.0 * 86400.0,
            squash="tanh",
            policy=build_rag_ripple_policy(kind="entity", scope="space", max_hops=1),
            description="Filing freshness confidence on extracted SEC 10-K relations.",
        )
        await rag.save_signal_spec(fresh_spec)

        for eid in fy24_edge_ids:
            await rag.emit_relation_signal(eid, "filing_freshness", 1.0, spec=fresh_spec, propagate=False)
        for eid in fy06_edge_ids:
            await rag.emit_relation_signal(eid, "filing_freshness", -1.0, spec=fresh_spec, propagate=False)

        # Also emit document-level source signals on FY2024 (+1.0) and FY2006 (-1.0)
        # so raw document chunks in mix mode are signal-ranked and min_signal-filtered too!
        await rag.emit_source_signal(
            "05_Boeing_10K_FY2024.txt", "filing_freshness", 1.0, spec=fresh_spec, propagate=False, space="boeing"
        )
        await rag.emit_source_signal(
            "01_Boeing_10K_FY2006.txt", "filing_freshness", -1.0, spec=fresh_spec, propagate=False, space="boeing"
        )

        top_rels_pos = await rag.get_top_relations_by_signal(
            "filing_freshness", limit=5, descending=True, space="boeing"
        )
        top_rels_neg = await rag.get_top_relations_by_signal(
            "filing_freshness", limit=5, descending=False, space="boeing"
        )

        expC_rows = []
        for q in FRESHNESS_QUERIES:
            kw = await rag.extractor.extract_keywords(q)
            hl = list(kw.high_level_keywords or [])
            ll = list(kw.low_level_keywords or [])

            r_base = await rag.query_data(
                q, QueryParam(mode="mix", top_k=8, space="boeing", hl_keywords=hl, ll_keywords=ll)
            )
            r_mod = await rag.query_data(
                q,
                QueryParam(
                    mode="mix",
                    top_k=8,
                    space="boeing",
                    hl_keywords=hl,
                    ll_keywords=ll,
                    signal_channel="filing_freshness",
                    signal_weight=0.8,
                    include_signals_in_context=True,
                ),
            )
            r_filt = await rag.query_data(
                q,
                QueryParam(
                    mode="mix",
                    top_k=8,
                    space="boeing",
                    hl_keywords=hl,
                    ll_keywords=ll,
                    signal_channel="filing_freshness",
                    signal_weight=0.8,
                    min_signal=-0.2,
                    include_signals_in_context=True,
                ),
            )

            def _rel_stats(resp: Dict[str, Any]) -> Dict[str, Any]:
                rels = resp["data"]["relationships"][:10]
                chunks = resp["data"].get("chunks", [])
                eids = [str(r.get("edge_id")) for r in rels]
                fy24_hits = sum(1 for eid in eids if eid in fy24_edge_ids)
                fy06_hits = sum(1 for eid in eids if eid in fy06_edge_ids)
                fy24_top3 = sum(1 for eid in eids[:3] if eid in fy24_edge_ids)
                fy06_chunks = sum(
                    1 for c in chunks if "FY2006" in str((c.get("metadata") or {}).get("document", ""))
                )
                fy24_chunks = sum(
                    1 for c in chunks if "FY2024" in str((c.get("metadata") or {}).get("document", ""))
                )
                sig_tags = sum(1 for r in rels if r.get("signals"))
                return {
                    "top10_count": len(rels),
                    "fy24_in_top10": fy24_hits,
                    "fy06_in_top10": fy06_hits,
                    "fy24_in_top3": fy24_top3,
                    "fy24_chunks": fy24_chunks,
                    "fy06_chunks": fy06_chunks,
                    "rels_with_signal_tags": sig_tags,
                }

            expC_rows.append({
                "query": q,
                "baseline": _rel_stats(r_base),
                "modulated": _rel_stats(r_mod),
                "filtered": _rel_stats(r_filt),
            })

        expC_summary = {
            "fy24_relations_tagged": len(fy24_edge_ids),
            "fy06_relations_tagged": len(fy06_edge_ids),
            "top_positive_rel_value": round(top_rels_pos[0][1], 4) if top_rels_pos else 0.0,
            "top_negative_rel_value": round(top_rels_neg[0][1], 4) if top_rels_neg else 0.0,
            "baseline_avg_fy24_top10": round(statistics.mean(r["baseline"]["fy24_in_top10"] for r in expC_rows), 2),
            "modulated_avg_fy24_top10": round(statistics.mean(r["modulated"]["fy24_in_top10"] for r in expC_rows), 2),
            "filtered_avg_fy24_top10": round(statistics.mean(r["filtered"]["fy24_in_top10"] for r in expC_rows), 2),
            "baseline_avg_fy24_top3": round(statistics.mean(r["baseline"]["fy24_in_top3"] for r in expC_rows), 2),
            "modulated_avg_fy24_top3": round(statistics.mean(r["modulated"]["fy24_in_top3"] for r in expC_rows), 2),
            "filtered_avg_fy24_top3": round(statistics.mean(r["filtered"]["fy24_in_top3"] for r in expC_rows), 2),
            "baseline_avg_fy06_top10": round(statistics.mean(r["baseline"]["fy06_in_top10"] for r in expC_rows), 2),
            "modulated_avg_fy06_top10": round(statistics.mean(r["modulated"]["fy06_in_top10"] for r in expC_rows), 2),
            "filtered_avg_fy06_top10": round(statistics.mean(r["filtered"]["fy06_in_top10"] for r in expC_rows), 2),
            "baseline_avg_fy06_chunks": round(statistics.mean(r["baseline"]["fy06_chunks"] for r in expC_rows), 2),
            "filtered_avg_fy06_chunks": round(statistics.mean(r["filtered"]["fy06_chunks"] for r in expC_rows), 2),
            "baseline_avg_fy24_chunks": round(statistics.mean(r["baseline"]["fy24_chunks"] for r in expC_rows), 2),
            "filtered_avg_fy24_chunks": round(statistics.mean(r["filtered"]["fy24_chunks"] for r in expC_rows), 2),
            "details": expC_rows,
        }
        results["experiments"]["expC_relation_signal_freshness"] = expC_summary
        print(
            f"Exp C: FY24 top3 {expC_summary['baseline_avg_fy24_top3']} -> {expC_summary['modulated_avg_fy24_top3']} "
            f"(filtered {expC_summary['filtered_avg_fy24_top3']}), "
            f"FY24 top10 {expC_summary['baseline_avg_fy24_top10']} -> {expC_summary['filtered_avg_fy24_top10']}, "
            f"stale FY06 chunks {expC_summary['baseline_avg_fy06_chunks']} -> {expC_summary['filtered_avg_fy06_chunks']}"
        )

        # ------------------------------------------------------------------
        # Experiment D: SignalSpec Persistence Round-Trip + Synthesis Shift
        # ------------------------------------------------------------------
        print("\n=== Experiment D: SignalSpec Persistence & Synthesis Shift ===")
        rag_fresh_conn = GraphRAG(build_config(realm, enable_signals=True))
        await rag_fresh_conn.initialize()
        try:
            loaded_spec = await rag_fresh_conn.get_signal_spec("filing_freshness")
            all_specs = await rag_fresh_conn.list_signal_specs()
            spec_roundtrip_ok = (
                loaded_spec is not None
                and loaded_spec.name == "filing_freshness"
                and loaded_spec.squash == "tanh"
                and abs((loaded_spec.half_life_seconds or 0.0) - 180.0 * 86400.0) < 1.0
            )
            synth_q = FRESHNESS_QUERIES[0]
            ans_base = await rag_fresh_conn.query(synth_q, QueryParam(mode="mix", top_k=6, space="boeing"))
            ans_filt = await rag_fresh_conn.query(
                synth_q,
                QueryParam(
                    mode="mix",
                    top_k=6,
                    space="boeing",
                    signal_channel="filing_freshness",
                    signal_weight=0.8,
                    min_signal=-0.2,
                    include_signals_in_context=True,
                ),
            )
        finally:
            await rag_fresh_conn.close()

        base_txt = str(ans_base.get("answer", ""))
        filt_txt = str(ans_filt.get("answer", ""))
        expD_summary = {
            "spec_roundtrip_passed": spec_roundtrip_ok,
            "persisted_specs_count": len(all_specs),
            "query": synth_q,
            "baseline_mentions_2006_legacy": any(k in base_txt.lower() for k in ("2006", "rocketdyne", "aew&c", "department of justice")),
            "filtered_mentions_2006_legacy": any(k in filt_txt.lower() for k in ("2006", "rocketdyne", "aew&c", "department of justice")),
            "filtered_mentions_2024_events": any(k in filt_txt.lower() for k in ("2024", "alaska", "737-9", "door plug", "iam 751", "faa")),
            "baseline_answer_excerpt": base_txt[:500],
            "filtered_answer_excerpt": filt_txt[:500],
        }
        results["experiments"]["expD_persistence_and_synthesis"] = expD_summary
        print(
            f"Exp D: spec_roundtrip={spec_roundtrip_ok}, "
            f"legacy_2006 base={expD_summary['baseline_mentions_2006_legacy']} -> filt={expD_summary['filtered_mentions_2006_legacy']}, "
            f"2024_events_in_filt={expD_summary['filtered_mentions_2024_events']}"
        )

        results["usage"] = {**usage_totals, "api_cost_usd": 0.0}

        if not keep_realm:
            await rag.store.client.drop_realm(realm, cascade=True)
            print(f"Cleaned up temporary eval realm '{realm}'.")

    finally:
        await rag.close()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "signals_boeing_eval_qwen3_8b.json"
    md_path = REPORTS_DIR / "signals_boeing_eval_qwen3_8b.md"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    md_path.write_text(render_boeing_report(results), encoding="utf-8")
    print(f"\nWrote Boeing reports:\n  {json_path}\n  {md_path}")
    return results


def render_boeing_report(res: Dict[str, Any]) -> str:
    gs = res["graph_stats"]
    ea = res["experiments"]["expA_hub_bleed_ablation"]
    eb = res["experiments"]["expB_concept_signal_propagation"]
    ec = res["experiments"]["expC_relation_signal_freshness"]
    ed = res["experiments"]["expD_persistence_and_synthesis"]
    u = res["usage"]

    lines = [
        "# Boeing Multi-Year SEC 10-K Signals Evaluation Report (Local Ollama `qwen3:8b`)",
        "",
        f"* **Timestamp (UTC):** `{res['timestamp_utc']}`",
        f"* **Stack:** `post-graph==1.19.0`, `post-graph-rag==1.25.0`, PostgreSQL 18, Ollama (`{res['model']}` + `{res['embedding_model']}` {res['embedding_dim']}-d)",
        "* **Corpus:** Real Boeing SEC 10-K MD&A filings (`FY2006`, `FY2020`, `FY2024`) from `evaluation/sec_boeing/`",
        f"* **Graph:** {gs['entities']} entities, {gs['relations']} relations ({gs['fy2024_exclusive_entities']} FY2024-only, {gs['fy2020_exclusive_entities']} FY2020-only, {gs['fy2006_exclusive_entities']} FY2006-only, {gs['multi_era_bridge_hubs']} multi-era bridge hubs)",
        f"* **LLM Usage & Cost:** {u['calls']} calls ({u['prompt_tokens']:,} prompt tokens, {u['completion_tokens']:,} completion tokens, {u['embedding_calls']} embedding calls), **\\$0.00 API cost**",
        "",
        "## Experiment A: Hub-Bleed & RipplePolicy Ablation",
        f"Seeds: FY2024 `{ea['seed_fy2024']}` (`+1.0`) vs FY2006 `{ea['seed_fy2006']}` (`-1.0`).",
        "",
        "| Policy | FY2024 Mean (n) | FY2006 Mean (n) | Separation Gap | Cross-Era Bleed |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in ea["policies"]:
        lines.append(
            f"| `{row['policy']}` | {row['fy2024_mean_signal']:+.4f} ({row['fy2024_reached']}) "
            f"| {row['fy2006_mean_signal']:+.4f} ({row['fy2006_reached']}) "
            f"| **{row['separation_gap']:+.4f}** | {row['cross_era_bleed_count']} ({row['cross_era_bleed_rate']*100:.1f}%) |"
        )

    lines.extend([
        "",
        "## Experiment B: Concept-Layer Signal Propagation",
        f"* Emitted `risk_alert (+1.0)` on `Aviation Safety and FAA Oversight`: updated **{eb['concept_nodes_updated']}** nodes.",
        f"* Concept signals: `{eb['concept_signals']}` (Legacy concept leakage: `{eb['legacy_concept_leakage']}`).",
        f"* Grounded safety entities rippled: **{eb['safety_entities_rippled']}/{eb['safety_entities_grounded']}** (mean `{eb['safety_entities_mean_signal']:+.4f}`), legacy entity leakage: `{eb['legacy_entities_leakage']}`.",
        f"* Retrieval with `use_concepts=True, signal_channel='risk_alert'`: top concept = **`{eb['top_retrieved_concept']}`** ({eb['retrieved_concepts_with_signal_tags']}/{eb['retrieved_concepts_count']} tagged).",
        "",
        "## Experiment C: Direct Relation-Level Signal Modulation & Freshness Filtering",
        f"* Tagged {ec['fy24_relations_tagged']} FY2024 relations (`+1.0`, `tanh={ec['top_positive_rel_value']:+.4f}`) and {ec['fy06_relations_tagged']} FY2006 relations (`-1.0`, `tanh={ec['top_negative_rel_value']:+.4f}`) on `filing_freshness` (`propagate=False`).",
        "",
        "| Mode | FY2024 in Top-3 Rels | FY2024 in Top-10 Rels | Stale FY2006 Chunks |",
        "| --- | ---: | ---: | ---: |",
        f"| Baseline (no signals) | {ec['baseline_avg_fy24_top3']} | {ec['baseline_avg_fy24_top10']} | {ec['baseline_avg_fy06_chunks']} |",
        f"| Signal Modulated (`weight=0.8`) | {ec['modulated_avg_fy24_top3']} | {ec['modulated_avg_fy24_top10']} | - |",
        f"| Signal Filtered (`min_signal=-0.2`) | **{ec['filtered_avg_fy24_top3']}** | **{ec['filtered_avg_fy24_top10']}** | **{ec['filtered_avg_fy06_chunks']}** |",
        "",
        "## Experiment D: Persisted SignalSpec Round-Trip & Synthesis Shift",
        f"* `save_signal_spec` -> fresh client `get_signal_spec` round-trip: **{'PASS' if ed['spec_roundtrip_passed'] else 'FAIL'}** ({ed['persisted_specs_count']} persisted specs).",
        f"* Legacy 2006 mentions in answer: baseline=`{ed['baseline_mentions_2006_legacy']}` -> filtered=`{ed['filtered_mentions_2006_legacy']}`; 2024 events present in filtered=`{ed['filtered_mentions_2024_events']}`.",
    ])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    reuse = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else None
    keep = "--keep-realm" in sys.argv
    asyncio.run(run_boeing_eval(reuse_realm=reuse, keep_realm=keep))
