"""Paired LongMemEval knowledge-update accuracy benchmark for Signals (100% local Ollama).

STRICTLY LOCAL: uses only Ollama (`qwen3-8b-nothink` + `nomic-embed-text`) on
`http://localhost:11434/v1` and PostgreSQL 18 ($0.00 API cost). All database
access goes strictly through post-graph-rag and post-graph APIs.

Methodology (paired, matching evaluation/longmemeval/ablate_retrieval.py):
  - Indexes each real LongMemEval `knowledge-update` instance ONCE chronologically
    using the official CONVERSATIONAL_PROMPT.
  - Compares 4 paired arms on the IDENTICAL graph (eliminating indexing variance):
      1. baseline                 (enable_signals=False, pre-today baseline)
      2. signals_neutral          (enable_signals=True, zero signals emitted)
      3. signals_recency          (chronological session-recency signals, weight=0.65)
      4. signals_recency_filtered (same + min_signal=-0.2)
  - Grades every arm against the official LongMemEval ground-truth answer using
    the official JUDGE_PROMPT on local `qwen3-8b-nothink`.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set

from post_graph import SignalSpec

from post_graph_rag import DocumentMetadata, GraphRAG, QueryParam, RAGConfig
from post_graph_rag.llm import LLMService
from post_graph_rag.signals import build_rag_ripple_policy

REPO_ROOT = Path(__file__).resolve().parent.parent
LME_DIR = REPO_ROOT / "evaluation" / "longmemeval"
REPORTS_DIR = REPO_ROOT / "reports"

MODEL_NAME = "qwen3-8b-nothink"
EMBED_MODEL = "nomic-embed-text"
EMBED_DIM = 768
API_BASE = "http://localhost:11434/v1"
DB_URI = "postgresql://localhost:5432/postgres"

# Load official prompts & date parser from evaluation/longmemeval/run.py
_spec = importlib.util.spec_from_file_location("lme_run", LME_DIR / "run.py")
assert _spec and _spec.loader
_lme_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_lme_run)

CONVERSATIONAL_PROMPT = _lme_run.CONVERSATIONAL_PROMPT
JUDGE_PROMPT = _lme_run.JUDGE_PROMPT
parse_date = _lme_run.parse_date


def render_compact_session(turns: List[Dict[str, Any]], date_str: str) -> str:
    """Render a real LongMemEval session keeping 100% of user turns and concise assistant turns.

    In LongMemEval, assistant replies often run 2,000+ chars of generic advice while
    CONVERSATIONAL_PROMPT instructs extracting user facts only. Keeping every user
    turn verbatim plus the first 280 chars of each assistant reply preserves all
    user statements and confirmations while keeping local 8B extraction tractable.
    """
    lines = [f"[Conversation on {date_str}]"] if date_str else []
    for t in turns:
        role = t.get("role", "user")
        content = (t.get("content") or "").strip()
        if not content:
            continue
        if role != "user" and len(content) > 280:
            content = content[:280].rsplit(" ", 1)[0] + " ..."
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def select_instances(limit: int = 8) -> List[Dict[str, Any]]:
    """Select compact real LongMemEval knowledge-update instances (2+ dated sessions)."""
    data = json.loads((LME_DIR / "oracle.json").read_text(encoding="utf-8"))
    ku = [
        d for d in data
        if d.get("question_type") == "knowledge-update"
        and len(d.get("haystack_sessions") or []) >= 2
    ]
    ku.sort(
        key=lambda d: sum(
            len(m.get("content", ""))
            for s in d["haystack_sessions"]
            for m in s
            if m.get("role") == "user"
        )
    )
    return ku[:limit]


async def grade_local(judge_llm: LLMService, question: str, gold: Any, answer: str) -> bool:
    """Grade answer against gold using official JUDGE_PROMPT on local qwen3-8b-nothink."""
    prompt = JUDGE_PROMPT.format(question=question, gold=str(gold), answer=answer)
    raw = await judge_llm.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        role="auxiliary",
    )
    text = str(raw).strip().upper()
    if "INCORRECT" in text:
        return False
    return "CORRECT" in text


async def evaluate_instance(
    idx: int,
    inst: Dict[str, Any],
    judge_llm: LLMService,
    run_id: str,
    usage_totals: Dict[str, int],
) -> Dict[str, Any]:
    qid = inst["question_id"]
    question = inst["question"]
    gold = inst["answer"]
    realm = f"eval_lme_{run_id}_{idx}"

    def on_usage(ev: Any) -> None:
        usage_totals["calls"] += 1
        usage_totals["prompt_tokens"] += int(getattr(ev, "prompt_tokens", 0) or 0)
        usage_totals["completion_tokens"] += int(getattr(ev, "completion_tokens", 0) or 0)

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
        pool_max_size=4,
        gleaning_passes=0,
        max_concurrent_chunks=1,
        chunk_chars=2400,
        embed_relations=True,
        merge_strategy="rrf",
        extraction_prompt=CONVERSATIONAL_PROMPT,
        enable_signals=True,
        signal_scope="space",
        on_usage=on_usage,
    )
    rag = GraphRAG(cfg)
    await rag.initialize()

    try:
        # Sort sessions chronologically (matching evaluation/longmemeval/run.py)
        sessions = list(
            zip(
                inst["haystack_dates"],
                inst["haystack_session_ids"],
                inst["haystack_sessions"],
            )
        )
        sessions.sort(key=lambda s: parse_date(s[0]) or s[0])

        # Index sessions chronologically and record which relation IDs & doc names appeared in each session
        session_rel_ids: List[Set[str]] = []
        session_doc_names: List[str] = []
        seen_rel_ids: Set[str] = set()
        t_idx = time.perf_counter()

        for s_idx, (raw_date, sid, turns) in enumerate(sessions):
            d_str = parse_date(raw_date)
            text = render_compact_session(turns, d_str)
            doc_name = f"{sid}_{d_str}"
            meta = DocumentMetadata(
                source=f"longmemeval/{qid}/{sid}",
                document=doc_name,
                category=f"session_{s_idx}",
                space="default",
            )
            await rag.index_document(text, metadata=meta, space="default")
            cur_edges = await rag.store.client.get_edges("relations", realm, space="default")
            cur_ids = {str(e.id) for e in cur_edges}
            new_ids = cur_ids - seen_rel_ids
            session_rel_ids.append(new_ids)
            session_doc_names.append(doc_name)
            seen_rel_ids = cur_ids

        idx_s = time.perf_counter() - t_idx
        ents = await rag.store.client.get_vertices("entities", realm, space="default")
        rels = await rag.store.client.get_edges("relations", realm, space="default")

        # Extract query keywords ONCE so all 4 arms see identical keywords
        kw = await rag.extractor.extract_keywords(question)
        hl = list(kw.high_level_keywords or [])
        ll = list(kw.low_level_keywords or [])

        # Arm 1: Pre-today baseline (enable_signals=False, use_signals_in_retrieval=False)
        rag.config.enable_signals = False
        rag.config.use_signals_in_retrieval = False
        ans_base = (
            await rag.query(
                question,
                QueryParam(mode="mix", top_k=8, space="default", hl_keywords=hl, ll_keywords=ll),
            )
        ).get("answer", "")
        ok_base = await grade_local(judge_llm, question, gold, ans_base)

        # Arm 2: Signals enabled, zero signals emitted (neutrality check)
        rag.config.enable_signals = True
        rag.config.use_signals_in_retrieval = True
        rag.config.retrieval_signal_channel = "session_recency"
        rag.config.retrieval_signal_weight = 0.65
        ans_neut = (
            await rag.query(
                question,
                QueryParam(mode="mix", top_k=8, space="default", hl_keywords=hl, ll_keywords=ll),
            )
        ).get("answer", "")
        ok_neut = await grade_local(judge_llm, question, gold, ans_neut)

        # Emit chronological session-recency signals on relations:
        # older sessions -> negative, latest session -> positive (+1.0)
        recency_spec = SignalSpec(
            name="session_recency",
            half_life_seconds=90.0 * 86400.0,
            squash="tanh",
            policy=build_rag_ripple_policy(kind="entity", scope="space", max_hops=1),
            description="Chronological session recency for conversational memory updates.",
        )
        rag.register_signal_spec(recency_spec)
        n_sess = len(session_rel_ids)
        for s_idx, rids in enumerate(session_rel_ids):
            if n_sess == 1:
                delta = 1.0
            else:
                # Linearly map [0 .. n_sess-1] -> [-0.8 .. +1.0]
                delta = -0.8 + (1.8 * s_idx / (n_sess - 1))
            for eid in rids:
                await rag.emit_relation_signal(
                    eid, "session_recency", delta, spec=recency_spec, propagate=False
                )

        # Arm 3: Signal-modulated retrieval + context signal tags
        ans_mod = (
            await rag.query(
                question,
                QueryParam(
                    mode="mix",
                    top_k=8,
                    space="default",
                    hl_keywords=hl,
                    ll_keywords=ll,
                    signal_channel="session_recency",
                    signal_weight=0.65,
                    include_signals_in_context=True,
                ),
            )
        ).get("answer", "")
        ok_mod = await grade_local(judge_llm, question, gold, ans_mod)

        # Arm 4: Signal-modulated + min_signal=-0.2 filtering older superseded session relations
        ans_filt = (
            await rag.query(
                question,
                QueryParam(
                    mode="mix",
                    top_k=8,
                    space="default",
                    hl_keywords=hl,
                    ll_keywords=ll,
                    signal_channel="session_recency",
                    signal_weight=0.65,
                    min_signal=-0.2,
                    include_signals_in_context=True,
                ),
            )
        ).get("answer", "")
        ok_filt = await grade_local(judge_llm, question, gold, ans_filt)

        # Arm 5 (v1.26.0): Also emit document-level session_recency signals across session chunks
        # via emit_source_signal so raw chunks from superseded sessions are ranked/filtered too.
        for s_idx, doc_name in enumerate(session_doc_names):
            delta = 1.0 if n_sess == 1 else -0.8 + (1.8 * s_idx / (n_sess - 1))
            await rag.emit_source_signal(
                doc_name, "session_recency", delta, spec=recency_spec, propagate=False, space="default"
            )
        ans_full = (
            await rag.query(
                question,
                QueryParam(
                    mode="mix",
                    top_k=8,
                    space="default",
                    hl_keywords=hl,
                    ll_keywords=ll,
                    signal_channel="session_recency",
                    signal_weight=0.65,
                    min_signal=-0.2,
                    include_signals_in_context=True,
                ),
            )
        ).get("answer", "")
        ok_full = await grade_local(judge_llm, question, gold, ans_full)

        row = {
            "question_id": qid,
            "question": question,
            "gold": str(gold),
            "sessions": n_sess,
            "entities": len(ents),
            "relations": len(rels),
            "index_seconds": round(idx_s, 1),
            "arms": {
                "baseline": {"correct": ok_base, "answer": ans_base[:300]},
                "signals_neutral": {"correct": ok_neut, "answer": ans_neut[:300]},
                "signals_recency": {"correct": ok_mod, "answer": ans_mod[:300]},
                "signals_recency_filtered": {"correct": ok_filt, "answer": ans_filt[:300]},
                "signals_full_filtered": {"correct": ok_full, "answer": ans_full[:300]},
            },
        }
        print(
            f"[{idx+1}] {qid} (E={len(ents)}, R={len(rels)}, {idx_s:.0f}s) | "
            f"base={'OK' if ok_base else 'XX'} | neut={'OK' if ok_neut else 'XX'} | "
            f"rec={'OK' if ok_mod else 'XX'} | filt={'OK' if ok_filt else 'XX'} | "
            f"full={'OK' if ok_full else 'XX'} | gold={str(gold)[:35]!r}"
        )
        await rag.store.client.drop_realm(realm, cascade=True)
        return row
    finally:
        await rag.close()


async def main() -> None:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    instances = select_instances(limit=limit)
    usage_totals = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    judge_llm = LLMService(
        RAGConfig(
            api_base=API_BASE,
            api_key="ollama",
            model=MODEL_NAME,
            embedding_model=EMBED_MODEL,
            embedding_dim=EMBED_DIM,
        )
    )

    print(
        f"=== Paired LongMemEval knowledge-update Eval ({len(instances)} instances, "
        f"100% local Ollama {MODEL_NAME}, $0.00 cost) ==="
    )
    rows = []
    for idx, inst in enumerate(instances):
        rows.append(await evaluate_instance(idx, inst, judge_llm, run_id, usage_totals))

    arms = [
        "baseline",
        "signals_neutral",
        "signals_recency",
        "signals_recency_filtered",
        "signals_full_filtered",
    ]
    summary: Dict[str, Any] = {}
    base_scores = [r["arms"]["baseline"]["correct"] for r in rows]
    base_acc = sum(base_scores) / len(rows) if rows else 0.0

    for arm in arms:
        sc = [r["arms"][arm]["correct"] for r in rows]
        acc = sum(sc) / len(rows) if rows else 0.0
        better = sum(1 for b, a in zip(base_scores, sc) if a and not b)
        worse = sum(1 for b, a in zip(base_scores, sc) if b and not a)
        same = len(rows) - better - worse
        summary[arm] = {
            "correct": sum(sc),
            "total": len(rows),
            "accuracy": round(acc, 4),
            "delta_vs_baseline": round(acc - base_acc, 4),
            "better": better,
            "worse": worse,
            "unchanged": same,
        }

    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": "LongMemEval (knowledge-update, paired)",
        "model": MODEL_NAME,
        "embedding_model": EMBED_MODEL,
        "api_cost_usd": 0.0,
        "usage": usage_totals,
        "summary": summary,
        "instances": rows,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "signals_longmemeval_qwen3_8b.json"
    md_path = REPORTS_DIR / "signals_longmemeval_qwen3_8b.md"
    json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = [
        "# LongMemEval (`knowledge-update`) Paired Signals Accuracy Report (Local Ollama `qwen3:8b`)",
        "",
        f"* **Timestamp (UTC):** `{out['timestamp_utc']}`",
        f"* **Stack:** `post-graph==1.19.0`, `post-graph-rag==1.25.0`, PostgreSQL 18, local Ollama `{MODEL_NAME}` + `{EMBED_MODEL}` (**\\$0.00 API cost**)",
        f"* **Instances:** {len(rows)} real `knowledge-update` instances from `evaluation/longmemeval/oracle.json` (indexed once per instance, paired across all 4 arms)",
        "",
        "## Paired Accuracy Summary",
        "",
        "| Arm | Correct / Total | Accuracy | Delta vs Baseline | Better / Worse / Unchanged |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for arm in arms:
        s = summary[arm]
        delta_str = "baseline" if arm == "baseline" else f"{s['delta_vs_baseline']*100:+.1f} pts"
        bwu = "-" if arm == "baseline" else f"{s['better']} / {s['worse']} / {s['unchanged']}"
        lines.append(
            f"| `{arm}` | {s['correct']} / {s['total']} | **{s['accuracy']*100:.1f}%** | {delta_str} | {bwu} |"
        )
    lines.extend([
        "",
        "## Per-Instance Breakdown",
        "",
        "| ID | Question | Gold | Base | Neutral | Recency | Rel-Filt | Full-Filt |",
        "| --- | --- | --- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in rows:
        a = r["arms"]
        lines.append(
            f"| `{r['question_id']}` | {r['question'][:60]} | {r['gold'][:30]} "
            f"| {'PASS' if a['baseline']['correct'] else 'FAIL'} "
            f"| {'PASS' if a['signals_neutral']['correct'] else 'FAIL'} "
            f"| {'PASS' if a['signals_recency']['correct'] else 'FAIL'} "
            f"| {'PASS' if a['signals_recency_filtered']['correct'] else 'FAIL'} "
            f"| {'PASS' if a['signals_full_filtered']['correct'] else 'FAIL'} |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n=== LongMemEval Summary ===")
    for arm in arms:
        s = summary[arm]
        print(
            f"  {arm:26s}: {s['correct']}/{s['total']} ({s['accuracy']*100:.1f}%) "
            f"[delta {s['delta_vs_baseline']*100:+.1f} pts, +{s['better']}/-{s['worse']}/={s['unchanged']}]"
        )
    print(f"Wrote reports:\n  {json_path}\n  {md_path}")


if __name__ == "__main__":
    asyncio.run(main())
