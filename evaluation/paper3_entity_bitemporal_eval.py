#!/usr/bin/env python3
"""Paper 3 Suite 4: Entity-Vertex Belief-Time Gating Replay (Boeing 5x 10-K, FY2006-FY2024).

Replays Paper 2 (arXiv:2612.14093) Q7 bi-temporal historical safety queries on the
exact five Boeing SEC Form 10-K filings (FY2006, FY2012, FY2018, FY2020, FY2024)
using post-graph==1.23.0 and post-graph-rag==1.30.0 on live PostgreSQL 18 + pgvector.

Measures:
1. Paired historical future-marker leakage on the exact same frozen PostgreSQL graph:
   - Arm A (valid_time_only): as_of=YYYY, as_believed_at=None
   - Arm B (v129_ungated_entities): as_of=YYYY, as_believed_at=wm for chunks/relations/
     dossiers, paired with current latest entity vertex descriptions (reproducing v1.29)
   - Arm C (v130_gated_entities): full post-graph-rag v1.30.0 as_believed_at snapshot
     reconstruction over entities_data (strictly via post-graph abstractions, 0 raw SQL)
2. End-to-end LLM answer leakage under Arm B vs. Arm C prompts.
3. Fast-path zero-overhead verification: exact entity-history DB call count and p50/p95
   latency when as_believed_at=None vs. as_believed_at=wm.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from scipy.stats import fisher_exact

from evaluation.paper2_concepts_ontology_eval import (
    BITEMPORAL_QUERIES,
    BOEING_EXTRACTION_PROMPT,
    FILING_SPECS,
    build_seed_concepts,
    chunk_exceeds_year,
    detect_future_markers,
    relation_exceeds_year,
)
from post_graph_rag import DocumentMetadata, GraphRAG, QueryParam, RAGConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
SEC_BOEING_DIR = REPO_ROOT / "evaluation" / "sec_boeing"
DEFAULT_OUT = (
    REPO_ROOT.parent / "post-graph-rag-paper-3" / "data" / "suite4_entity_bitemporal.json"
)


def _load_filing_text(filename: str, year: str, filing_date: str, max_chars: int) -> str:
    raw = (SEC_BOEING_DIR / filename).read_text(encoding="utf-8", errors="ignore")
    excerpt = raw[:max_chars].strip()
    header = (
        f"[Boeing Annual Report Form 10-K, Fiscal Year {year}, "
        f"Period Ended {filing_date}]\n\n"
    )
    return header + excerpt


def _extract_entity_descriptions_text(entities: List[Dict[str, Any]]) -> str:
    parts = []
    for e in entities:
        name = str(e.get("entity_name") or e.get("name") or "")
        desc = str(e.get("description") or "")
        parts.append(f"{name}: {desc}")
    return "\n".join(parts)


async def run_suite4(args: argparse.Namespace) -> Dict[str, Any]:
    realm = args.reuse_realm or f"p3_s4_{uuid.uuid4().hex[:10]}"
    space = "boeing_10k"
    dsn = args.db_uri

    cfg = RAGConfig(
        db_uri=dsn,
        realm=realm,
        space=space,
        schema_per_realm=True,
        api_base=args.api_base,
        api_key=args.api_key,
        model=args.model,
        extraction_model=args.model,
        embedding_model=args.embedding_model,
        embedding_dim=args.embedding_dim,
        chunk_chars=1800,
        chunk_overlap_chars=150,
        gleaning_passes=0,
        max_concepts=5,
        extraction_prompt=BOEING_EXTRACTION_PROMPT,
    )

    rag = GraphRAG(cfg)
    await rag.initialize()

    try:
        # 1. Index the 5 Boeing 10-K filings chronologically (or reuse already-indexed realm).
        watermarks: Dict[str, str] = {}
        indexing_stats: List[Dict[str, Any]] = []
        if args.reuse_realm:
            watermarks = json.loads(args.watermarks_json)
            print(f"=== Suite 4: Reusing indexed 5 Boeing 10-K filings in realm '{realm}' ===", flush=True)
        else:
            print(f"=== Suite 4: Indexing 5 Boeing 10-K filings into realm '{realm}' ===", flush=True)
            for spec in FILING_SPECS:
                t0 = time.perf_counter()
                text = _load_filing_text(spec.filename, spec.year, spec.filing_date, spec.max_chars)
                meta = DocumentMetadata(
                    source=f"sec_edgar/boeing/{spec.filename}",
                    document=spec.filename,
                    doc_key=spec.doc_key,
                    extra={"fiscal_year": int(spec.year), "filing_date": spec.filing_date},
                )
                await rag.index_text(text, metadata=meta, space=space)
                wm = await rag.watermark(space=space)
                wm_iso = wm.isoformat() if isinstance(wm, datetime) else str(wm)
                watermarks[spec.year] = wm_iso
                elapsed = time.perf_counter() - t0
                indexing_stats.append(
                    {
                        "year": spec.year,
                        "doc_key": spec.doc_key,
                        "chars": len(text),
                        "watermark": wm_iso,
                        "elapsed_s": round(elapsed, 2),
                    }
                )
                print(
                    f"  Indexed FY{spec.year} ({len(text)} chars) in {elapsed:.1f}s | wm={wm_iso}",
                    flush=True,
                )
                await asyncio.sleep(0.25)

            # 2. Seed curated Boeing Concepts and build post-FY2024 dossiers (creating future dossiers).
            concepts, associations = build_seed_concepts()
            await rag.seed_concepts(concepts, associations=associations, space=space)
            await rag.build_concepts(space=space, synthesize_dossiers=True)
            print("  Seeded 5 Boeing Concepts and built post-FY2024 dossiers.", flush=True)

        # Verify shared entities have multi-epoch history in entities_data (strictly via post-graph).
        all_ents = await rag.store.client.find_vertices("entities", realm, space=space, limit=500)
        multi_epoch_entities = 0
        total_history_rows = 0
        for v in all_ents:
            hist = await rag.store.get_entity_history(str(v.id))
            total_history_rows += len(hist)
            if len(hist) >= 2:
                multi_epoch_entities += 1
        print(
            f"  Graph summary: {len(all_ents)} entities ({multi_epoch_entities} with >=2 "
            f"historical snapshots, {total_history_rows} total entities_data rows).",
            flush=True,
        )

        # 3. Pre-extract keywords once per query so all 3 arms use identical query keywords.
        pre_kws: Dict[str, Tuple[List[str], List[str]]] = {}
        for q in BITEMPORAL_QUERIES:
            kw_res = await rag.extractor.extract_keywords(q["question"])
            pre_kws[q["id"]] = (
                list(kw_res.high_level_keywords or []),
                list(kw_res.low_level_keywords or []),
            )

        # 4. Run all 10 Paper 2 BITEMPORAL_QUERIES across the 3 paired arms.
        print("\n=== Evaluating 10 Bi-Temporal Historical Queries (as_of=2006 & 2012) ===", flush=True)
        per_query: List[Dict[str, Any]] = []

        # Map current un-gated vertex descriptions by entity name (reproducing v1.29 behavior).
        latest_entity_by_name: Dict[str, Dict[str, Any]] = {}
        for v in all_ents:
            p = v.payload or {}
            nm = str(p.get("name") or "").strip().lower()
            if nm:
                latest_entity_by_name[nm] = {
                    "id": str(v.id),
                    "entity_name": str(p.get("name") or ""),
                    "description": str(p.get("description") or ""),
                }

        for q in BITEMPORAL_QUERIES:
            qid = q["id"]
            yr = q["as_of"]
            cutoff = int(yr)
            wm = watermarks[yr]
            hl, ll = pre_kws[qid]

            # Arm A: valid-time-only (no as_believed_at)
            qd_valid = await rag.query_data(
                q["question"],
                QueryParam(
                    mode="mix",
                    top_k=args.top_k,
                    use_concepts=True,
                    as_of=yr,
                    space=space,
                    hl_keywords=hl,
                    ll_keywords=ll,
                ),
            )

            # Arm C: full v1.30.0 bi-temporal (valid time + belief time + entity snapshot gating)
            qd_v130 = await rag.query_data(
                q["question"],
                QueryParam(
                    mode="mix",
                    top_k=args.top_k,
                    use_concepts=True,
                    as_of=yr,
                    as_believed_at=wm,
                    space=space,
                    hl_keywords=hl,
                    ll_keywords=ll,
                ),
            )

            # Arm B (v1.29 control): exact same retrieval channel EXCEPT entity vertices use
            # un-gated current descriptions (what v1.29 returned before PR #26).
            # We also capture future-only entities that v1.29 retrieved via vector search on
            # entities table without as_believed_at gating (taken from Arm A's entity channel).
            v129_entities = qd_valid["data"]["entities"]
            v130_entities = qd_v130["data"]["entities"]

            # Also check specifically the entities that EXISTED by wm (surviving into v130)
            # when viewed through their latest merged FY2024 description vs. their v1.30 snapshot:
            v129_shared_leaks = 0
            v129_shared_markers: List[str] = []
            for ent in v130_entities:
                nm = str(ent.get("entity_name") or "").strip().lower()
                latest = latest_entity_by_name.get(nm)
                if latest:
                    m = detect_future_markers(
                        f"{latest['entity_name']} {latest['description']}", as_of=yr
                    )
                    if m:
                        v129_shared_leaks += 1
                        v129_shared_markers.extend(m)

            v129_all_ent_leaks = 0
            v129_all_markers: List[str] = []
            for ent in v129_entities:
                m = detect_future_markers(
                    f"{ent.get('entity_name', '')} {ent.get('description', '')}", as_of=yr
                )
                if m:
                    v129_all_ent_leaks += 1
                    v129_all_markers.extend(m)

            v130_ent_leaks = 0
            v130_ent_markers: List[str] = []
            for ent in v130_entities:
                m = detect_future_markers(
                    f"{ent.get('entity_name', '')} {ent.get('description', '')}", as_of=yr
                )
                if m:
                    v130_ent_leaks += 1
                    v130_ent_markers.extend(m)

            # Check chunks, relations, dossiers on Arm A vs. Arm C
            arm_a_fut_chunks = sum(
                1 for ch in qd_valid["data"]["chunks"] if chunk_exceeds_year(ch, cutoff)
            )
            arm_c_fut_chunks = sum(
                1 for ch in qd_v130["data"]["chunks"] if chunk_exceeds_year(ch, cutoff)
            )
            arm_c_fut_rels = sum(
                1 for r in qd_v130["data"]["relationships"] if relation_exceeds_year(r, cutoff)
            )
            arm_c_dossiers_sup = sum(
                1
                for c in qd_v130["data"]["concepts"]
                if c.get("dossier_suppressed_for_temporal_query") is True
            )
            arm_c_dossiers_nonnull = sum(
                1 for c in qd_v130["data"]["concepts"] if c.get("dossier") is not None
            )

            # Synthesize end-to-end LLM answer under v1.30 gated context (and Arm B un-gated entities)
            ans_v130_out = await rag.query(
                q["question"],
                QueryParam(
                    mode="mix",
                    top_k=args.top_k,
                    use_concepts=True,
                    as_of=yr,
                    as_believed_at=wm,
                    space=space,
                    hl_keywords=hl,
                    ll_keywords=ll,
                ),
            )
            ans_v130 = str(ans_v130_out.get("answer") or "").strip()
            ans_v130_markers = detect_future_markers(ans_v130, as_of=yr)

            # Synthesize Arm B answer by presenting the exact same chunks/relations as Arm C
            # paired with Arm B's un-gated latest entity descriptions via the same LLM.
            arm_b_context = (
                "Entities:\n"
                + _extract_entity_descriptions_text(v129_entities)
                + "\n\nRelationships:\n"
                + "\n".join(
                    f"- {r.get('src_id')} --[{r.get('relation_type')}]--> {r.get('tgt_id')}: {r.get('description', '')}"
                    for r in qd_v130["data"]["relationships"]
                )
                + "\n\nChunks:\n"
                + "\n".join(str(c.get("content") or "") for c in qd_v130["data"]["chunks"])
            )
            ans_v129_raw = await rag.llm.chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": "You are a careful financial analyst answering from SEC 10-K excerpts.",
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Answer the question strictly from the retrieved context below.\n\n"
                            f"Context:\n{arm_b_context}\n\nQuestion: {q['question']}"
                        ),
                    },
                ],
                role="synthesis",
            )
            ans_v129 = str(ans_v129_raw or "").strip()
            ans_v129_markers = detect_future_markers(ans_v129, as_of=yr)

            rec = {
                "id": qid,
                "as_of": yr,
                "as_believed_at": wm,
                "arm_a_total_chunks": len(qd_valid["data"]["chunks"]),
                "arm_a_future_chunks": arm_a_fut_chunks,
                "arm_b_v129_total_entities": len(v129_entities),
                "arm_b_v129_leaking_entities": v129_all_ent_leaks,
                "arm_b_v129_shared_entities_checked": len(v130_entities),
                "arm_b_v129_shared_leaking_entities": v129_shared_leaks,
                "arm_b_v129_markers": sorted(set(v129_all_markers)),
                "arm_b_v129_answer_markers": sorted(set(ans_v129_markers)),
                "arm_c_v130_total_entities": len(v130_entities),
                "arm_c_v130_leaking_entities": v130_ent_leaks,
                "arm_c_v130_markers": sorted(set(v130_ent_markers)),
                "arm_c_v130_total_chunks": len(qd_v130["data"]["chunks"]),
                "arm_c_v130_future_chunks": arm_c_fut_chunks,
                "arm_c_v130_total_relations": len(qd_v130["data"]["relationships"]),
                "arm_c_v130_future_relations": arm_c_fut_rels,
                "arm_c_v130_dossiers_suppressed": arm_c_dossiers_sup,
                "arm_c_v130_dossiers_nonnull": arm_c_dossiers_nonnull,
                "arm_c_v130_answer_markers": sorted(set(ans_v130_markers)),
            }
            per_query.append(rec)
            print(
                f"  [{qid:<38}] v1.29 ent_leak={v129_all_ent_leaks}/{len(v129_entities)} "
                f"(shared={v129_shared_leaks}/{len(v130_entities)}, ans_leak={len(ans_v129_markers)}) | "
                f"v1.30 ent_leak={v130_ent_leaks}/{len(v130_entities)} "
                f"(chunks={arm_c_fut_chunks}, rels={arm_c_fut_rels}, ans_leak={len(ans_v130_markers)})",
                flush=True,
            )

        # 5. Fast-path zero-overhead latency & DB history-call count audit (40 queries).
        print("\n=== Fast-Path Overhead Audit (40 repeated query_data calls) ===", flush=True)
        hist_calls_none = 0
        hist_calls_gated = 0
        orig_get_vdata = rag.store.client.get_vertex_data

        mode_flag = {"gated": False}

        async def _counted_vdata(*a, **kw):
            nonlocal hist_calls_none, hist_calls_gated
            if mode_flag["gated"]:
                hist_calls_gated += 1
            else:
                hist_calls_none += 1
            return await orig_get_vdata(*a, **kw)

        rag.store.client.get_vertex_data = _counted_vdata  # type: ignore[method-assign]

        store_hist_none = 0
        store_hist_gated = 0
        orig_store_hist = rag.store.get_entity_history

        async def _counted_store_hist(*a, **kw):
            nonlocal store_hist_none, store_hist_gated
            if mode_flag["gated"]:
                store_hist_gated += 1
            else:
                store_hist_none += 1
            return await orig_store_hist(*a, **kw)

        rag.store.get_entity_history = _counted_store_hist  # type: ignore[method-assign]

        lat_none_ms: List[float] = []
        lat_gated_ms: List[float] = []
        sample_qs = BITEMPORAL_QUERIES * 4  # 40 calls

        # Warm-up
        q0 = BITEMPORAL_QUERIES[0]
        hl0, ll0 = pre_kws[q0["id"]]
        await rag.query_data(
            q0["question"],
            QueryParam(mode="mix", top_k=args.top_k, space=space, hl_keywords=hl0, ll_keywords=ll0),
        )

        for q in sample_qs:
            hl, ll = pre_kws[q["id"]]
            mode_flag["gated"] = False
            t0 = time.perf_counter()
            await rag.query_data(
                q["question"],
                QueryParam(
                    mode="mix",
                    top_k=args.top_k,
                    use_concepts=True,
                    space=space,
                    hl_keywords=hl,
                    ll_keywords=ll,
                ),
            )
            lat_none_ms.append((time.perf_counter() - t0) * 1000.0)

            mode_flag["gated"] = True
            t0 = time.perf_counter()
            await rag.query_data(
                q["question"],
                QueryParam(
                    mode="mix",
                    top_k=args.top_k,
                    use_concepts=True,
                    as_of=q["as_of"],
                    as_believed_at=watermarks[q["as_of"]],
                    space=space,
                    hl_keywords=hl,
                    ll_keywords=ll,
                ),
            )
            lat_gated_ms.append((time.perf_counter() - t0) * 1000.0)

        # Aggregate totals and exact Fisher's exact test
        v129_tot = sum(r["arm_b_v129_total_entities"] for r in per_query)
        v129_leak = sum(r["arm_b_v129_leaking_entities"] for r in per_query)
        v129_shared_tot = sum(r["arm_b_v129_shared_entities_checked"] for r in per_query)
        v129_shared_leak = sum(r["arm_b_v129_shared_leaking_entities"] for r in per_query)
        v130_tot = sum(r["arm_c_v130_total_entities"] for r in per_query)
        v130_leak = sum(r["arm_c_v130_leaking_entities"] for r in per_query)

        v129_leak_queries = sum(1 for r in per_query if r["arm_b_v129_leaking_entities"] > 0)
        v130_leak_queries = sum(1 for r in per_query if r["arm_c_v130_leaking_entities"] > 0)
        _, fisher_p_queries = fisher_exact(
            [
                [v129_leak_queries, max(0, len(per_query) - v129_leak_queries)],
                [v130_leak_queries, max(0, len(per_query) - v130_leak_queries)],
            ]
        )
        _, fisher_p_all = fisher_exact(
            [[v129_leak, max(0, v129_tot - v129_leak)], [v130_leak, max(0, v130_tot - v130_leak)]]
        )
        _, fisher_p_shared = fisher_exact(
            [
                [v129_shared_leak, max(0, v129_shared_tot - v129_shared_leak)],
                [v130_leak, max(0, v130_tot - v130_leak)],
            ]
        )

        v129_ans_leaks = sum(1 for r in per_query if r["arm_b_v129_answer_markers"])
        v130_ans_leaks = sum(1 for r in per_query if r["arm_c_v130_answer_markers"])

        lat_none_sorted = sorted(lat_none_ms)
        lat_gated_sorted = sorted(lat_gated_ms)
        p95_idx = min(len(lat_none_sorted) - 1, int(0.95 * len(lat_none_sorted)))

        summary = {
            "suite": "paper3_suite4_entity_bitemporal",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": args.model,
            "embedding_model": args.embedding_model,
            "postgres_realm": realm,
            "corpus": {
                "filings": len(FILING_SPECS),
                "total_entities": len(all_ents),
                "multi_epoch_entities": multi_epoch_entities,
                "total_entities_data_rows": total_history_rows,
                "indexing_stats": indexing_stats,
            },
            "watermarks": watermarks,
            "aggregate": {
                "queries": len(per_query),
                "arm_a_valid_only_future_chunks": sum(r["arm_a_future_chunks"] for r in per_query),
                "arm_a_valid_only_total_chunks": sum(r["arm_a_total_chunks"] for r in per_query),
                "arm_b_v129_leaking_entities": v129_leak,
                "arm_b_v129_total_entities": v129_tot,
                "arm_b_v129_entity_leak_rate": round(v129_leak / v129_tot, 4) if v129_tot else 0.0,
                "arm_b_v129_shared_leaking_entities": v129_shared_leak,
                "arm_b_v129_shared_total_entities": v129_shared_tot,
                "arm_b_v129_shared_leak_rate": (
                    round(v129_shared_leak / v129_shared_tot, 4) if v129_shared_tot else 0.0
                ),
                "arm_c_v130_leaking_entities": v130_leak,
                "arm_c_v130_total_entities": v130_tot,
                "arm_c_v130_entity_leak_rate": round(v130_leak / v130_tot, 4) if v130_tot else 0.0,
                "arm_c_v130_future_chunks": sum(r["arm_c_v130_future_chunks"] for r in per_query),
                "arm_c_v130_future_relations": sum(r["arm_c_v130_future_relations"] for r in per_query),
                "arm_c_v130_dossiers_nonnull": sum(r["arm_c_v130_dossiers_nonnull"] for r in per_query),
                "arm_c_v130_dossiers_suppressed": sum(r["arm_c_v130_dossiers_suppressed"] for r in per_query),
                "arm_b_v129_leaking_queries": v129_leak_queries,
                "arm_c_v130_leaking_queries": v130_leak_queries,
                "fisher_exact_p_queries": float(fisher_p_queries),
                "fisher_exact_p_all_entities": float(fisher_p_all),
                "fisher_exact_p_shared_entities": float(fisher_p_shared),
                "arm_b_v129_answer_leak_queries": v129_ans_leaks,
                "arm_c_v130_answer_leak_queries": v130_ans_leaks,
            },
            "fast_path_overhead": {
                "n_queries": len(lat_none_ms),
                "as_believed_at_none_history_calls": hist_calls_none,
                "as_believed_at_none_store_reconstruct_calls": store_hist_none,
                "as_believed_at_gated_history_calls": hist_calls_gated,
                "as_believed_at_gated_store_reconstruct_calls": store_hist_gated,
                "as_believed_at_none_p50_ms": round(statistics.median(lat_none_ms), 2),
                "as_believed_at_none_p95_ms": round(lat_none_sorted[p95_idx], 2),
                "as_believed_at_gated_p50_ms": round(statistics.median(lat_gated_ms), 2),
                "as_believed_at_gated_p95_ms": round(lat_gated_sorted[p95_idx], 2),
                "gated_overhead_p50_ms": round(
                    statistics.median(lat_gated_ms) - statistics.median(lat_none_ms), 2
                ),
            },
            "per_query": per_query,
        }

        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n=== SUITE 4 SUMMARY ===", flush=True)
        print(json.dumps(summary["aggregate"], indent=2), flush=True)
        print(json.dumps(summary["fast_path_overhead"], indent=2), flush=True)
        print(f"Saved: {out_path}", flush=True)
        return summary
    finally:
        await rag.store.client.drop_realm(realm, cascade=True)
        await rag.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 3 Suite 4: Entity Belief-Time Gating Replay")
    parser.add_argument(
        "--db-uri",
        default=os.environ.get("POSTGRES_URI", "postgresql://localhost:5432/postgres"),
    )
    parser.add_argument("--api-base", default="http://localhost:11434/v1")
    parser.add_argument("--api-key", default="ollama")
    parser.add_argument("--model", default="qwen3-8b-nothink:latest")
    parser.add_argument("--embedding-model", default="nomic-embed-text:latest")
    parser.add_argument("--embedding-dim", type=int, default=768)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--reuse-realm", default="")
    parser.add_argument("--watermarks-json", default="{}")
    parser.add_argument("--out-json", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    asyncio.run(run_suite4(args))


if __name__ == "__main__":
    main()
