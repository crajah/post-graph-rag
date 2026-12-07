"""Real Multi-Year Source-Contamination & Single-Call Retraction Recovery Eval.

100% local Ollama (`qwen3-8b-nothink` + `nomic-embed-text`, $0.00 API cost) on
PostgreSQL 18. All database access goes strictly through post-graph-rag and
post-graph APIs.

Measures a unique v1.26.0 enterprise capability on 4 real conflicting Boeing
SEC 10-K filings (FY2006, FY2018, FY2020, FY2024) in `evaluation/sec_boeing/`:
  Stage 1 (contaminated_baseline):   All 4 filings active (`enable_signals=False`).
  Stage 2 (source_retracted):        Single-call `emit_source_signal(..., -1.0, propagate=True)`
                                     on stale/retracted filings (FY2006, FY2018, FY2020) and
                                     `+1.0` on authoritative FY2024, queried with `min_signal=-0.2`.
  Stage 3 (audit_preservation):      Non-destructive check: all historical chunks remain intact
                                     when querying without `min_signal`.
  Stage 4 (clean_retraction_clear):  `clear_source_signal(..., propagate=True)` restores every
                                     chunk and rippled entity to 0.000000 residual.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from post_graph import SignalSpec

from post_graph_rag import DocumentMetadata, GraphRAG, QueryParam, RAGConfig
from post_graph_rag.llm import LLMService
from post_graph_rag.signals import build_rag_ripple_policy

REPO_ROOT = Path(__file__).resolve().parent.parent
BOEING_DIR = REPO_ROOT / "evaluation" / "sec_boeing"
LME_DIR = REPO_ROOT / "evaluation" / "longmemeval"
REPORTS_DIR = REPO_ROOT / "reports"

MODEL_NAME = "qwen3-8b-nothink"
EMBED_MODEL = "nomic-embed-text"
EMBED_DIM = 768
API_BASE = "http://localhost:11434/v1"
DB_URI = "postgresql://localhost:5432/postgres"

# Load official LLM judge prompt
_lme_spec = importlib.util.spec_from_file_location("lme_run_ret", LME_DIR / "run.py")
assert _lme_spec and _lme_spec.loader
_lme = importlib.util.module_from_spec(_lme_spec)
_lme_spec.loader.exec_module(_lme)
JUDGE_PROMPT = _lme.JUDGE_PROMPT

# 4 real Boeing SEC 10-K filings with directly contradicting multi-year financials
# Excerpt lengths cover each filing's Overview + Consolidated Results of Operations.
FILINGS: List[Tuple[str, str, int]] = [
    ("01_Boeing_10K_FY2006.txt", "stale_fy2006", 3600),
    ("03_Boeing_10K_FY2018.txt", "stale_fy2018", 4600),
    ("04_Boeing_10K_FY2020.txt", "stale_fy2020", 7200),
    ("05_Boeing_10K_FY2024.txt", "current_fy2024", 6200),
]

STALE_DOCS = {
    "01_Boeing_10K_FY2006.txt",
    "03_Boeing_10K_FY2018.txt",
    "04_Boeing_10K_FY2020.txt",
}
CURRENT_DOC = "05_Boeing_10K_FY2024.txt"

# 8 real current-state questions where FY2006/FY2018/FY2020 hold real conflicting figures.
# Every gold answer comes verbatim from evaluation/sec_boeing/05_Boeing_10K_FY2024.txt.
CURRENT_STATE_QUESTIONS: List[Dict[str, str]] = [
    {
        "id": "q1_revenue_change",
        "question": "Did Boeing's total revenues increase or decrease in its latest fiscal year, and by how much?",
        "gold": "Revenues decreased by $11,277 million in 2024 compared with 2023 (driven by lower BCA and BDS revenues, partially offset by higher BGS revenues).",
    },
    {
        "id": "q2_net_income_loss",
        "question": "What was the latest GAAP net loss or earnings attributable to Boeing shareholders?",
        "gold": "Net loss attributable to Boeing shareholders was $11,817 million in 2024.",
    },
    {
        "id": "q3_bca_operating",
        "question": "What was Commercial Airplanes (BCA) operating profit or loss in the latest reported year?",
        "gold": "Commercial Airplanes (BCA) had an operating loss of $7,969 million in 2024 (with BCA revenues decreasing by $11,040 million).",
    },
    {
        "id": "q4_operating_margin",
        "question": "What was Boeing's consolidated operating margin in the most recent fiscal year?",
        "gold": "Operating margin was -16.1% (negative 16.1%) in 2024.",
    },
    {
        "id": "q5_faa_grounding",
        "question": "Which aircraft model was grounded by the FAA following an in-flight door plug incident, and which airline operated the flight?",
        "gold": "The 737-9 aircraft was grounded by the FAA following the January 5, 2024 Alaska Airlines flight where a mid-exit door plug detached in flight.",
    },
    {
        "id": "q6_labor_stoppage",
        "question": "What labor event reduced Boeing aircraft deliveries in the second half of the latest fiscal year?",
        "gold": "The IAM 751 work stoppage significantly reduced aircraft deliveries in the second half of 2024.",
    },
    {
        "id": "q7_iata_profit",
        "question": "What global airline industry net profit did IATA estimate for the latest year and forecast for the following year?",
        "gold": "IATA estimated 2024 industry-wide net profits of $31.5 billion and forecasted $36.6 billion for 2025.",
    },
    {
        "id": "q8_core_loss_per_share",
        "question": "What was Boeing's core operating loss and core loss per share in the latest fiscal year?",
        "gold": "Core operating loss was $11,811 million and core loss per share was -$20.38 ($20.38 loss per share) in 2024.",
    },
]


def load_excerpt(filename: str, max_chars: int) -> str:
    text = (BOEING_DIR / filename).read_text(encoding="utf-8")
    if len(text) <= max_chars:
        return text.strip()
    cut = text[:max_chars]
    nl = cut.rfind("\n")
    return (cut[:nl] if nl > max_chars // 2 else cut).strip()


async def grade_local(judge_llm: LLMService, question: str, gold: str, answer: str) -> bool:
    prompt = JUDGE_PROMPT.format(question=question, gold=gold, answer=answer)
    raw = await judge_llm.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        role="auxiliary",
    )
    txt = str(raw).strip().upper()
    return ("CORRECT" in txt) and ("INCORRECT" not in txt)


async def run_eval() -> Dict[str, Any]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    realm = f"eval_retract_{run_id}"
    usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def on_usage(ev: Any) -> None:
        usage["calls"] += 1
        usage["prompt_tokens"] += int(getattr(ev, "prompt_tokens", 0) or 0)
        usage["completion_tokens"] += int(getattr(ev, "completion_tokens", 0) or 0)

    cfg = RAGConfig(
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
        chunk_chars=2400,
        embed_relations=True,
        merge_strategy="rrf",
        enable_signals=True,
        signal_scope="space",
        on_usage=on_usage,
    )
    rag = GraphRAG(cfg)
    await rag.initialize()
    judge_llm = LLMService(
        RAGConfig(
            api_base=API_BASE,
            api_key="ollama",
            model=MODEL_NAME,
            embedding_model=EMBED_MODEL,
            embedding_dim=EMBED_DIM,
        )
    )

    print(f"=== Source-Contamination & Single-Call Retraction Recovery Eval (realm={realm}) ===")
    try:
        t_idx = time.perf_counter()
        indexed = []
        for fname, tag, max_c in FILINGS:
            excerpt = load_excerpt(fname, max_c)
            t0 = time.perf_counter()
            res = await rag.index_document(
                excerpt,
                metadata=DocumentMetadata(
                    source=f"sec_boeing/{fname}",
                    document=fname,
                    category=tag,
                    space="boeing",
                ),
                space="boeing",
            )
            dt = time.perf_counter() - t0
            print(f"Indexed {fname} ({len(excerpt)} chars) in {dt:.1f}s: entities={res.get('entities_extracted')}")
            indexed.append({"file": fname, "tag": tag, "chars": len(excerpt), "seconds": round(dt, 1)})
        idx_total_s = time.perf_counter() - t_idx

        all_docs = await rag.store.client.get_vertices("documents", realm, space="boeing")
        all_ents = await rag.store.client.get_vertices("entities", realm, space="boeing")
        all_rels = await rag.store.client.get_edges("relations", realm, space="boeing")
        print(f"Graph ready: {len(all_docs)} chunks, {len(all_ents)} entities, {len(all_rels)} relations ({idx_total_s:.1f}s)")

        # Extract query keywords once per question so baseline and retracted arms see identical keywords
        fixed_kws = []
        for item in CURRENT_STATE_QUESTIONS:
            kw = await rag.extractor.extract_keywords(item["question"])
            fixed_kws.append((list(kw.high_level_keywords or []), list(kw.low_level_keywords or [])))

        async def eval_arm(arm_name: str, *, signal_channel=None, min_signal=None, weight=0.75, include_ctx=False):
            rows = []
            for item, (hl, ll) in zip(CURRENT_STATE_QUESTIONS, fixed_kws):
                qp = QueryParam(
                    mode="mix",
                    top_k=6,
                    space="boeing",
                    hl_keywords=hl,
                    ll_keywords=ll,
                    signal_channel=signal_channel,
                    signal_weight=weight if signal_channel else None,
                    min_signal=min_signal,
                    include_signals_in_context=include_ctx,
                )
                qd = await rag.query_data(item["question"], qp)
                chunks = qd["data"]["chunks"]
                stale_chunks = sum(
                    1 for c in chunks if (c.get("metadata") or {}).get("document") in STALE_DOCS
                )
                current_chunks = sum(
                    1 for c in chunks if (c.get("metadata") or {}).get("document") == CURRENT_DOC
                )
                out = await rag.query(item["question"], qp)
                ans = str(out.get("answer", ""))
                ok = await grade_local(judge_llm, item["question"], item["gold"], ans)
                rows.append({
                    "id": item["id"],
                    "question": item["question"],
                    "gold": item["gold"],
                    "correct": ok,
                    "stale_chunks_retrieved": stale_chunks,
                    "current_chunks_retrieved": current_chunks,
                    "total_chunks_retrieved": len(chunks),
                    "answer_excerpt": ans[:280],
                })
                print(
                    f"  [{arm_name}] {item['id']:22s} | {'PASS' if ok else 'FAIL'} | "
                    f"stale_chunks={stale_chunks}/{len(chunks)} | cur_chunks={current_chunks}"
                )
            return rows

        # Stage 1: Contaminated Baseline (enable_signals=False)
        rag.config.enable_signals = False
        rag.config.use_signals_in_retrieval = False
        base_rows = await eval_arm("contaminated_baseline")

        # Stage 2: Single-call source demotion via emit_source_signal (propagate=True across doc_mentions)
        # Dynamically identify cross-era hub entities mentioned by BOTH stale and current filings
        # so hub-safe ripple (exclude_entity_ids) protects shared hubs while demoting stale-only entities.
        doc_by_id = {d.id: d for d in all_docs}
        dm_edges = await rag.store.client.get_edges("doc_mentions", realm, space="boeing")
        ent_doc_sets: Dict[str, set] = {}
        for e in dm_edges:
            doc_v = doc_by_id.get(e.from_id)
            if doc_v is not None:
                doc_name = (doc_v.payload.get("metadata") or {}).get("document", "")
                ent_doc_sets.setdefault(e.to_id, set()).add(doc_name)
        shared_hub_ids = sorted(
            eid
            for eid, dnames in ent_doc_sets.items()
            if (CURRENT_DOC in dnames) and bool(dnames & STALE_DOCS)
        )

        rag.config.enable_signals = True
        trust_spec = SignalSpec(
            name="source_trust",
            half_life_seconds=90.0 * 86400.0,
            squash="tanh",
            policy=build_rag_ripple_policy(
                kind="document",
                scope="space",
                max_hops=1,
                hop_decay=0.6,
                exclude_entity_ids=shared_hub_ids,
            ),
            description="Source-level trust & retraction channel (hub-safe).",
        )
        rag.register_signal_spec(trust_spec)

        retract_receipts = 0
        for stale_doc in sorted(STALE_DOCS):
            recs = await rag.emit_source_signal(
                stale_doc, "source_trust", -1.0, spec=trust_spec, propagate=True, space="boeing"
            )
            retract_receipts += len(recs)
        await rag.emit_source_signal(
            CURRENT_DOC, "source_trust", 1.0, spec=trust_spec, propagate=True, space="boeing"
        )

        # Also check how many entities were rippled by doc_mentions
        rippled_ents = await rag.get_top_entities_by_signal("source_trust", limit=100, space="boeing")
        retracted_rows = await eval_arm(
            "source_retracted",
            signal_channel="source_trust",
            min_signal=-0.2,
            weight=0.75,
            include_ctx=True,
        )

        # Stage 3: Non-destructive audit preservation check
        audit_docs = await rag.store.client.get_vertices("documents", realm, space="boeing")
        audit_preserved = len(audit_docs) == len(all_docs)

        # Stage 4: Exact retraction recovery via clear_source_signal
        for stale_doc in sorted(STALE_DOCS):
            await rag.clear_source_signal(
                stale_doc, "source_trust", spec=trust_spec, propagate=True, space="boeing"
            )
        await rag.clear_source_signal(
            CURRENT_DOC, "source_trust", spec=trust_spec, propagate=True, space="boeing"
        )
        rem_docs = await rag.get_top_documents_by_signal("source_trust", limit=100, space="boeing")
        rem_ents = await rag.get_top_entities_by_signal("source_trust", limit=100, space="boeing")
        max_doc_residual = max((abs(v) for _, v in rem_docs), default=0.0)
        max_ent_residual = max((abs(v) for _, v in rem_ents), default=0.0)

        base_acc = sum(r["correct"] for r in base_rows) / len(base_rows)
        ret_acc = sum(r["correct"] for r in retracted_rows) / len(retracted_rows)
        base_stale_rate = sum(r["stale_chunks_retrieved"] for r in base_rows) / max(
            1, sum(r["total_chunks_retrieved"] for r in base_rows)
        )
        ret_stale_rate = sum(r["stale_chunks_retrieved"] for r in retracted_rows) / max(
            1, sum(r["total_chunks_retrieved"] for r in retracted_rows)
        )
        better = sum(1 for b, r in zip(base_rows, retracted_rows) if r["correct"] and not b["correct"])
        worse = sum(1 for b, r in zip(base_rows, retracted_rows) if b["correct"] and not r["correct"])

        out = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "benchmark": "Multi-Year SEC 10-K Source Contamination & Retraction Recovery",
            "model": MODEL_NAME,
            "embedding_model": EMBED_MODEL,
            "api_cost_usd": 0.0,
            "usage": usage,
            "graph_stats": {
                "chunks": len(all_docs),
                "entities": len(all_ents),
                "relations": len(all_rels),
                "index_seconds": round(idx_total_s, 1),
                "stale_chunks_flagged": retract_receipts,
                "shared_hubs_excluded": len(shared_hub_ids),
                "entities_rippled_via_doc_mentions": len(rippled_ents),
            },
            "summary": {
                "baseline_correct": sum(r["correct"] for r in base_rows),
                "retracted_correct": sum(r["correct"] for r in retracted_rows),
                "total_questions": len(base_rows),
                "baseline_accuracy": round(base_acc, 4),
                "retracted_accuracy": round(ret_acc, 4),
                "accuracy_delta": round(ret_acc - base_acc, 4),
                "better": better,
                "worse": worse,
                "unchanged": len(base_rows) - better - worse,
                "baseline_stale_chunk_rate": round(base_stale_rate, 4),
                "retracted_stale_chunk_rate": round(ret_stale_rate, 4),
                "audit_preserved_non_destructive": audit_preserved,
                "clear_max_doc_residual": round(max_doc_residual, 6),
                "clear_max_entity_residual": round(max_ent_residual, 6),
            },
            "baseline_details": base_rows,
            "retracted_details": retracted_rows,
        }

        await rag.store.client.drop_realm(realm, cascade=True)
        print(f"Dropped temporary realm '{realm}'.")
    finally:
        await rag.close()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "signals_retraction_recovery_qwen3_8b.json"
    md_path = REPORTS_DIR / "signals_retraction_recovery_qwen3_8b.md"
    json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    s = out["summary"]
    lines = [
        "# Source-Contamination & Single-Call Retraction Recovery Report (Local Ollama `qwen3:8b`)",
        "",
        f"* **Timestamp (UTC):** `{out['timestamp_utc']}`",
        f"* **Stack:** `post-graph==1.19.0`, `post-graph-rag==1.26.0`, PostgreSQL 18, local Ollama `{MODEL_NAME}` + `{EMBED_MODEL}` (**$0.00 API cost**)",
        "* **Corpus:** 4 conflicting real Boeing SEC 10-K filings (`FY2006`, `FY2018`, `FY2020`, `FY2024`)",
        f"* **Graph:** {out['graph_stats']['chunks']} chunks, {out['graph_stats']['entities']} entities, {out['graph_stats']['relations']} relations",
        "",
        "## Paired Accuracy & Contamination Summary",
        "",
        "| Stage | Correct / Total | Accuracy | Stale-Chunk Contamination Rate | Better / Worse / Unchanged |",
        "| --- | ---: | ---: | ---: | --- |",
        f"| `contaminated_baseline` (`enable_signals=False`) | {s['baseline_correct']} / {s['total_questions']} | {s['baseline_accuracy']*100:.1f}% | {s['baseline_stale_chunk_rate']*100:.1f}% | - |",
        f"| **`source_retracted`** (`emit_source_signal` + `min_signal=-0.2`) | **{s['retracted_correct']} / {s['total_questions']}** | **{s['retracted_accuracy']*100:.1f}% ({s['accuracy_delta']*100:+.1f} pts)** | **{s['retracted_stale_chunk_rate']*100:.1f}%** | **{s['better']} / {s['worse']} / {s['unchanged']}** |",
        "",
        "## Governance & Reversibility Invariants",
        f"* **Non-destructive audit preservation:** `{s['audit_preserved_non_destructive']}` (all historical chunks remain intact in PostgreSQL).",
        f"* **Entities rippled via `doc_mentions`:** `{out['graph_stats']['entities_rippled_via_doc_mentions']}`.",
        f"* **Exact retraction recovery (`clear_source_signal`):** max document residual `{s['clear_max_doc_residual']}`, max entity residual `{s['clear_max_entity_residual']}`.",
        "",
        "## Per-Question Breakdown",
        "",
        "| ID | Question | Baseline | Retracted | Base Stale Chunks | Retracted Stale Chunks |",
        "| --- | --- | :---: | :---: | ---: | ---: |",
    ]
    for b, r in zip(base_rows, retracted_rows):
        lines.append(
            f"| `{b['id']}` | {b['question'][:55]} | {'PASS' if b['correct'] else 'FAIL'} "
            f"| {'PASS' if r['correct'] else 'FAIL'} "
            f"| {b['stale_chunks_retrieved']}/{b['total_chunks_retrieved']} "
            f"| {r['stale_chunks_retrieved']}/{r['total_chunks_retrieved']} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"\n=== Retraction Eval Summary ===\n"
        f"  Baseline : {s['baseline_correct']}/{s['total_questions']} ({s['baseline_accuracy']*100:.1f}%), stale_rate={s['baseline_stale_chunk_rate']*100:.1f}%\n"
        f"  Retracted: {s['retracted_correct']}/{s['total_questions']} ({s['retracted_accuracy']*100:.1f}%), stale_rate={s['retracted_stale_chunk_rate']*100:.1f}%, +{s['better']}/-{s['worse']}/={s['unchanged']}\n"
        f"  Clear residuals: doc={s['clear_max_doc_residual']}, entity={s['clear_max_entity_residual']}"
    )
    print(f"Wrote reports:\n  {json_path}\n  {md_path}")
    return out


if __name__ == "__main__":
    asyncio.run(run_eval())
