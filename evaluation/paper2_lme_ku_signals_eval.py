"""Full 78-Instance LongMemEval knowledge-update Paired Frontier Signals Ablation.

Paper #2 flagship paired ablation evaluating `post-graph-rag` continuous-time
decaying signals across ALL 78 `knowledge-update` instances from
`evaluation/longmemeval/oracle.json` on PostgreSQL 18 via an OpenAI-compatible
LiteLLM / OpenRouter proxy.

All database operations go strictly through `post-graph-rag` and `post-graph`
APIs (zero raw SQL). Realm cleanup uses serialized `drop_realm(..., cascade=True)`.

Paired 4-Arm Design (each instance indexed ONCE chronologically with
CONVERSATIONAL_PROMPT into its own `schema_per_realm=True` realm; query keywords
extracted ONCE per instance and reused across all 4 arms; unlimited context
tokens and full reasoning):
  1. baseline                  : enable_signals=False
  2. signals_neutral           : enable_signals=True, 0 emitted signals
                                 (measures exact rank neutrality vs baseline)
  3. signals_relation_only     : v1.25 relation-only recency_trust signals
                                 (-1.0 on older sessions, +1.0 on latest session),
                                 queried with signal_weight=0.65, min_signal=-0.2,
                                 include_signals_in_context=True
  4. signals_full_chunk_and_rel: v1.26 adds emit_source_signal(..., -1.0/+1.0,
                                 propagate=False) across session chunks, queried
                                 with min_signal=-0.2 on BOTH relations and chunks
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from post_graph import SignalSpec

from post_graph_rag import DocumentMetadata, GraphRAG, QueryParam, RAGConfig
from post_graph_rag import __version__ as PGR_VERSION
from post_graph_rag.llm import LLMService
from post_graph_rag.signals import build_rag_ripple_policy

REPO_ROOT = Path(__file__).resolve().parent.parent
LME_DIR = REPO_ROOT / "evaluation" / "longmemeval"
DATA_FILE = LME_DIR / "oracle.json"
REPORTS_DIR = REPO_ROOT / "reports"
CKPT_DIR = REPORTS_DIR / "paper2_lme_ku_checkpoints"

DEFAULT_API_BASE = "http://127.0.0.1:4000/v1"
DEFAULT_DB_URI = "postgresql://localhost:5432/postgres"
DEFAULT_MODEL = "google/gemini-3.6-flash"
DEFAULT_AUX_MODEL = "openai/gpt-oss-120b"
DEFAULT_EMBED_MODEL = "google/gemini-embedding-001"
DEFAULT_EMBED_DIM = 1536
DEFAULT_JUDGES = [
    "openai/gpt-oss-120b",
    "deepseek/deepseek-v4.1-flash-1017",
    "qwen/qwen3.8-flash",
]

ARMS: Tuple[str, ...] = (
    "baseline",
    "signals_neutral",
    "signals_relation_only",
    "signals_full_chunk_and_rel",
)

SIGNAL_CHANNEL = "recency_trust"
SIGNAL_WEIGHT = 0.65
MIN_SIGNAL = -0.2

# Fallback per-token USD rates if proxy omits x-litellm-response-cost header
FALLBACK_RATES: Dict[str, Tuple[float, float]] = {
    "google/gemini-3.6-flash": (0.75e-6, 3.75e-6),
    "openai/gpt-oss-120b": (0.03e-6, 0.19e-6),
    "deepseek/deepseek-v4.1-flash-1017": (0.036e-6, 0.50e-6),
    "qwen/qwen3.8-flash": (0.11e-6, 0.38e-6),
    "google/gemini-embedding-001": (0.15e-6, 0.0),
}

# Load official CONVERSATIONAL_PROMPT, JUDGE_PROMPT, and parse_date from evaluation/longmemeval/run.py
_lme_spec = importlib.util.spec_from_file_location("lme_run_p2", LME_DIR / "run.py")
assert _lme_spec and _lme_spec.loader
_lme_run = importlib.util.module_from_spec(_lme_spec)
_lme_spec.loader.exec_module(_lme_run)

CONVERSATIONAL_PROMPT: str = _lme_run.CONVERSATIONAL_PROMPT
JUDGE_PROMPT: str = _lme_run.JUDGE_PROMPT
parse_date = _lme_run.parse_date

ABSTENTION_JUDGE_PROMPT = """You are grading an UNANSWERABLE (abstention) question about a user's chat history.

Mark CORRECT if the candidate answer recognizes that the required information is missing, not mentioned, or cannot be determined from the chat history (even if worded differently from the reference explanation).
Mark INCORRECT if the candidate hallucinates an answer or falsely answers about a different entity or topic instead of abstaining.

Question: {question}
Reference explanation: {gold}
Candidate answer: {answer}

Reply with exactly one word: CORRECT or INCORRECT."""

_ACTIVE_INST_LEDGER: contextvars.ContextVar[Optional["UsageLedger"]] = contextvars.ContextVar(
    "paper2_lme_ku_active_inst_ledger", default=None
)


class UsageLedger:
    """Async-safe usage and exact OpenRouter USD spend ledger."""

    def __init__(self) -> None:
        self.total_usd = 0.0
        self.by_model_usd: Dict[str, float] = defaultdict(float)
        self.by_op_usd: Dict[str, float] = defaultdict(float)
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0

    def record_event(self, ev: Any) -> None:
        model = str(
            getattr(ev, "model_served", None)
            or getattr(ev, "model_requested", None)
            or "unknown"
        )
        op = str(getattr(ev, "op", "unknown"))
        pt = int(getattr(ev, "prompt_tokens", 0) or 0)
        ct = int(getattr(ev, "completion_tokens", 0) or 0)
        cached = int(getattr(ev, "cached_tokens", 0) or 0)
        cost = getattr(ev, "header_cost_usd", None)
        if cost is None:
            cost = getattr(ev, "usage_cost_usd", None)
        if cost is None:
            in_r, out_r = FALLBACK_RATES.get(model, (0.75e-6, 3.75e-6))
            cost = pt * in_r + ct * out_r
        cost_f = float(cost or 0.0)
        self.calls += 1
        self.prompt_tokens += pt
        self.completion_tokens += ct
        self.cached_tokens += cached
        self.total_usd += cost_f
        self.by_model_usd[model] += cost_f
        self.by_op_usd[op] += cost_f

    def merge_snapshot(self, snap: Dict[str, Any]) -> None:
        self.total_usd += float(snap.get("total_usd", 0.0) or 0.0)
        self.calls += int(snap.get("calls", 0) or 0)
        self.prompt_tokens += int(snap.get("prompt_tokens", 0) or 0)
        self.completion_tokens += int(snap.get("completion_tokens", 0) or 0)
        self.cached_tokens += int(snap.get("cached_tokens", 0) or 0)
        for m, v in (snap.get("by_model_usd") or {}).items():
            self.by_model_usd[m] += float(v or 0.0)
        for op, v in (snap.get("by_op_usd") or {}).items():
            self.by_op_usd[op] += float(v or 0.0)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "total_usd": round(self.total_usd, 6),
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "by_model_usd": {k: round(v, 6) for k, v in sorted(self.by_model_usd.items())},
            "by_op_usd": {k: round(v, 6) for k, v in sorted(self.by_op_usd.items())},
        }


def parse_session_datetime(raw: str) -> datetime:
    """Parse LongMemEval timestamp '2023/05/24 (Wed) 21:51' for exact chronological sorting."""
    m = re.match(r"(\d{4})/(\d{2})/(\d{2})\s*\([^)]*\)\s*(\d{2}):(\d{2})", raw or "")
    if m:
        return datetime(
            int(m.group(1)),
            int(m.group(2)),
            int(m.group(3)),
            int(m.group(4)),
            int(m.group(5)),
        )
    m2 = re.match(r"(\d{4})/(\d{2})/(\d{2})", raw or "")
    if m2:
        return datetime(int(m2.group(1)), int(m2.group(2)), int(m2.group(3)))
    return datetime.min


def format_session_timestamp(raw: str) -> str:
    """Format '2023/05/24 (Wed) 21:51' -> '2023-05-24 21:51' (or '2023-05-24')."""
    m = re.match(r"(\d{4})/(\d{2})/(\d{2})\s*\([^)]*\)\s*(\d{2}:\d{2})", raw or "")
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)} {m.group(4)}"
    return parse_date(raw)


def render_full_session(turns: Sequence[Dict[str, Any]], raw_date: str) -> str:
    """Render a full LongMemEval session verbatim with ISO date/time header."""
    ts_str = format_session_timestamp(raw_date)
    lines = [f"[Conversation on {ts_str}]"] if ts_str else []
    for t in turns:
        role = t.get("role", "user")
        content = (t.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def exact_mcnemar_p(better: int, worse: int) -> float:
    """Exact two-sided McNemar binomial p-value for discordant paired outcomes."""
    n = better + worse
    if n <= 0:
        return 1.0
    k = min(better, worse)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def parse_verdict(raw: str) -> Optional[bool]:
    txt = str(raw or "").strip().upper()
    if "INCORRECT" in txt:
        return False
    if "CORRECT" in txt:
        return True
    return None


async def judge_answer_panel(
    judges: Sequence[Tuple[str, LLMService]],
    *,
    qid: str,
    question: str,
    gold: str,
    answer: str,
    judge_sem: asyncio.Semaphore,
) -> Tuple[bool, Dict[str, bool]]:
    """Grade one answer with an independent 3-judge majority panel (retry once if unparseable)."""
    is_abs = "_abs" in qid
    template = ABSTENTION_JUDGE_PROMPT if is_abs else JUDGE_PROMPT
    prompt = template.format(question=question, gold=gold, answer=answer)

    async def call_one(j_name: str, j_llm: LLMService) -> Tuple[str, Optional[bool]]:
        for attempt in range(2):
            async with judge_sem:
                try:
                    raw = await j_llm.chat_completion(
                        messages=[{"role": "user", "content": prompt}],
                        role="auxiliary",
                    )
                    verdict = parse_verdict(str(raw))
                    if verdict is not None:
                        return j_name, verdict
                except Exception as exc:
                    if attempt == 1:
                        print(
                            f"  [judge warn] {qid} {j_name}: {type(exc).__name__}: {str(exc)[:120]}",
                            flush=True,
                        )
        return j_name, None

    pairs = await asyncio.gather(*(call_one(name, llm) for name, llm in judges))
    votes: Dict[str, bool] = {name: verdict for name, verdict in pairs if verdict is not None}
    if not votes:
        return False, votes
    ok = sum(1 for v in votes.values() if v) > (len(votes) / 2.0)
    return ok, votes


def extract_chunk_metrics(
    out: Dict[str, Any],
    *,
    older_doc_keys: Set[str],
    latest_doc_key: str,
) -> Dict[str, Any]:
    """Compute retrieved ordering and stale-session chunk contamination metrics."""
    docs = out.get("retrieved_documents") or []
    chunk_ids: List[str] = []
    chunk_doc_keys: List[str] = []
    stale_chunks = 0
    latest_chunks = 0
    for c in docs:
        chunk_ids.append(str(c.get("chunk_id", "")))
        meta = c.get("metadata") or {}
        dk = str(meta.get("doc_key") or meta.get("document") or "")
        chunk_doc_keys.append(dk)
        if dk in older_doc_keys:
            stale_chunks += 1
        elif dk == latest_doc_key:
            latest_chunks += 1
    total_chunks = len(docs)
    stale_rate = (stale_chunks / total_chunks) if total_chunks > 0 else 0.0
    return {
        "chunk_ids": chunk_ids,
        "chunk_doc_keys": chunk_doc_keys,
        "entities": list(out.get("retrieved_entities") or []),
        "relations": list(out.get("retrieved_graph_triples") or []),
        "total_chunks": total_chunks,
        "stale_chunks": stale_chunks,
        "latest_chunks": latest_chunks,
        "stale_chunk_rate": round(stale_rate, 6),
    }


def make_realm_name(qid: str, run_tag: str) -> str:
    """Create a valid, unique PostgreSQL schema-safe realm name per instance."""
    safe_qid = re.sub(r"[^a-z0-9_]", "_", qid.lower())
    return f"p2_lme_{safe_qid}_{run_tag}"[:58]


async def evaluate_instance(
    idx: int,
    total: int,
    inst: Dict[str, Any],
    *,
    args: argparse.Namespace,
    api_key: str,
    judges: Sequence[Tuple[str, LLMService]],
    inst_sem: asyncio.Semaphore,
    api_sem: asyncio.Semaphore,
    judge_sem: asyncio.Semaphore,
    drop_lock: asyncio.Lock,
    live_ledger: UsageLedger,
    run_tag: str,
) -> Dict[str, Any]:
    qid = str(inst["question_id"])
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"inst_{qid}.json"

    if args.resume and ckpt_path.exists():
        cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if cached.get("completed") is True:
            arms_c = cached["arms"]
            print(
                f"[{idx + 1:02d}/{total}] {qid} RESUMED | "
                f"base={'OK' if arms_c['baseline']['correct'] else 'XX'} "
                f"neut={'OK' if arms_c['signals_neutral']['correct'] else 'XX'} "
                f"rel={'OK' if arms_c['signals_relation_only']['correct'] else 'XX'} "
                f"full={'OK' if arms_c['signals_full_chunk_and_rel']['correct'] else 'XX'} | "
                f"neutral_rank={cached['rank_neutrality']['exact_all']}",
                flush=True,
            )
            return cached

    async with inst_sem:
        inst_ledger = UsageLedger()
        token = _ACTIVE_INST_LEDGER.set(inst_ledger)

        def on_usage_both(ev: Any) -> None:
            inst_ledger.record_event(ev)
            live_ledger.record_event(ev)

        realm = make_realm_name(qid, run_tag)
        question = str(inst["question"])
        gold = str(inst["answer"])
        q_date = parse_date(str(inst.get("question_date") or ""))
        asked_question = f"Today is {q_date}. {question}" if q_date else question

        cfg = RAGConfig(
            api_base=args.api_base,
            api_key=api_key,
            model=args.model,
            auxiliary_model=args.aux_model,
            embedding_model=args.embedding_model,
            embedding_dim=args.embedding_dim,
            db_uri=args.db_uri,
            realm=realm,
            schema_per_realm=True,
            pool_min_size=1,
            pool_max_size=4,
            gleaning_passes=args.gleaning_passes,
            max_concurrent_chunks=args.chunk_concurrency,
            chunk_chars=args.chunk_chars,
            embed_relations=True,
            merge_strategy="rrf",
            extraction_prompt=CONVERSATIONAL_PROMPT,
            enable_signals=True,
            signal_scope="space",
            max_retries=20,
            retry_deadline_secs=900,
            on_usage=on_usage_both,
        )
        rag = GraphRAG(cfg)
        await rag.initialize()

        try:
            # Sort sessions chronologically using full date + time precision
            sessions = list(
                zip(
                    inst["haystack_dates"],
                    inst["haystack_session_ids"],
                    inst["haystack_sessions"],
                )
            )
            sessions.sort(key=lambda s: parse_session_datetime(s[0]))

            session_doc_keys: List[str] = []
            session_new_rel_ids: List[Set[str]] = []
            seen_rel_ids: Set[str] = set()
            t_idx = time.perf_counter()

            for s_idx, (raw_date, sid, turns) in enumerate(sessions):
                d_str = parse_date(raw_date)
                doc_key = f"{sid}_{d_str}" if d_str else str(sid)
                text = render_full_session(turns, raw_date)
                meta = DocumentMetadata(
                    source=f"longmemeval/{qid}/{sid}",
                    document=doc_key,
                    doc_key=doc_key,
                    category=f"session_{s_idx}",
                    space="default",
                )
                async with api_sem:
                    try:
                        await rag.index_document(text, metadata=meta, space="default")
                    except Exception as first_exc:
                        # Fallback to default document prompt if conversational prompt
                        # fails on a ShareGPT code/prose wall session.
                        orig_prompt = rag.extractor._system_prompt
                        rag.extractor._system_prompt = None
                        try:
                            await rag.index_document(text, metadata=meta, space="default")
                            print(
                                f"  [fallback] {qid} {sid}: conversational extraction failed "
                                f"({type(first_exc).__name__}); default prompt succeeded",
                                flush=True,
                            )
                        finally:
                            rag.extractor._system_prompt = orig_prompt

                cur_edges = await rag.store.client.get_edges("relations", realm, space="default")
                cur_ids = {str(e.id) for e in cur_edges}
                session_new_rel_ids.append(cur_ids - seen_rel_ids)
                session_doc_keys.append(doc_key)
                seen_rel_ids = cur_ids

            idx_s = time.perf_counter() - t_idx
            all_docs = await rag.store.client.get_vertices("documents", realm, space="default")
            all_ents = await rag.store.client.get_vertices("entities", realm, space="default")
            all_rels = await rag.store.client.get_edges("relations", realm, space="default")
            all_rel_ids = [str(e.id) for e in all_rels]

            older_doc_keys_list = session_doc_keys[:-1]
            older_doc_keys = set(older_doc_keys_list)
            latest_doc_key = session_doc_keys[-1]

            # Extract query keywords ONCE using auxiliary model and reuse across all 4 arms
            async with api_sem:
                kw = await rag.extractor.extract_keywords(question)
            hl = list(kw.high_level_keywords or [])
            ll = list(kw.low_level_keywords or [])

            async def run_and_grade(
                arm_name: str,
                qp: QueryParam,
            ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
                t_q = time.perf_counter()
                async with api_sem:
                    out = await rag.query(asked_question, qp)
                q_s = time.perf_counter() - t_q
                ans = str(out.get("answer", "")).strip()
                metrics = extract_chunk_metrics(
                    out,
                    older_doc_keys=older_doc_keys,
                    latest_doc_key=latest_doc_key,
                )
                ok, votes = await judge_answer_panel(
                    judges,
                    qid=qid,
                    question=question,
                    gold=gold,
                    answer=ans,
                    judge_sem=judge_sem,
                )
                arm_row = {
                    "arm": arm_name,
                    "correct": ok,
                    "votes": votes,
                    "query_seconds": round(q_s, 2),
                    "total_chunks": metrics["total_chunks"],
                    "stale_chunks": metrics["stale_chunks"],
                    "latest_chunks": metrics["latest_chunks"],
                    "stale_chunk_rate": metrics["stale_chunk_rate"],
                    "retrieved_entities_count": len(metrics["entities"]),
                    "retrieved_relations_count": len(metrics["relations"]),
                    "answer": ans[:1500],
                }
                return arm_row, metrics

            # Arm 1: baseline (enable_signals=False)
            rag.config.enable_signals = False
            rag.config.use_signals_in_retrieval = False
            base_row, base_meta = await run_and_grade(
                "baseline",
                QueryParam(
                    mode="mix",
                    top_k=args.top_k,
                    max_total_tokens=None,
                    max_entity_tokens=None,
                    max_relation_tokens=None,
                    space="default",
                    hl_keywords=hl,
                    ll_keywords=ll,
                ),
            )

            # Arm 2: signals_neutral (enable_signals=True, 0 emitted signals)
            rag.config.enable_signals = True
            rag.config.use_signals_in_retrieval = True
            rag.config.retrieval_signal_channel = SIGNAL_CHANNEL
            rag.config.retrieval_signal_weight = SIGNAL_WEIGHT
            neut_row, neut_meta = await run_and_grade(
                "signals_neutral",
                QueryParam(
                    mode="mix",
                    top_k=args.top_k,
                    max_total_tokens=None,
                    max_entity_tokens=None,
                    max_relation_tokens=None,
                    space="default",
                    hl_keywords=hl,
                    ll_keywords=ll,
                    signal_channel=SIGNAL_CHANNEL,
                    signal_weight=SIGNAL_WEIGHT,
                    include_signals_in_context=True,
                ),
            )

            chunks_neutral = base_meta["chunk_ids"] == neut_meta["chunk_ids"]
            entities_neutral = base_meta["entities"] == neut_meta["entities"]
            relations_neutral = base_meta["relations"] == neut_meta["relations"]
            rank_neutrality = {
                "chunks_exact": chunks_neutral,
                "entities_exact": entities_neutral,
                "relations_exact": relations_neutral,
                "exact_all": bool(chunks_neutral and entities_neutral and relations_neutral),
            }

            # Register recency_trust signal spec
            recency_spec = SignalSpec(
                name=SIGNAL_CHANNEL,
                half_life_seconds=90.0 * 86400.0,
                squash="tanh",
                policy=build_rag_ripple_policy(kind="entity", scope="space", max_hops=1),
                description="Chronological session recency trust for knowledge updates.",
            )
            rag.register_signal_spec(recency_spec)

            # Arm 3 (v1.25): relation-only recency_trust signals (older=-1.0, latest=+1.0)
            rel_prov = await rag.store.get_relation_source_doc_keys(all_rel_ids, space="default")
            latest_new_rel_ids = session_new_rel_ids[-1] if session_new_rel_ids else set()
            old_rel_emitted = 0
            latest_rel_emitted = 0
            for eid in all_rel_ids:
                dks = set(rel_prov.get(eid, []))
                is_latest = (latest_doc_key in dks) or (not dks and eid in latest_new_rel_ids)
                if is_latest:
                    await rag.emit_relation_signal(
                        eid, SIGNAL_CHANNEL, 1.0, spec=recency_spec, propagate=False
                    )
                    latest_rel_emitted += 1
                else:
                    await rag.emit_relation_signal(
                        eid, SIGNAL_CHANNEL, -1.0, spec=recency_spec, propagate=False
                    )
                    old_rel_emitted += 1

            rel_only_row, _ = await run_and_grade(
                "signals_relation_only",
                QueryParam(
                    mode="mix",
                    top_k=args.top_k,
                    max_total_tokens=None,
                    max_entity_tokens=None,
                    max_relation_tokens=None,
                    space="default",
                    hl_keywords=hl,
                    ll_keywords=ll,
                    signal_channel=SIGNAL_CHANNEL,
                    signal_weight=SIGNAL_WEIGHT,
                    min_signal=MIN_SIGNAL,
                    include_signals_in_context=True,
                ),
            )

            # Arm 4 (v1.26): ALSO emit document/source signals (older=-1.0, latest=+1.0, propagate=False)
            old_chunks_signaled = 0
            for old_dk in older_doc_keys_list:
                recs = await rag.emit_source_signal(
                    old_dk,
                    SIGNAL_CHANNEL,
                    -1.0,
                    spec=recency_spec,
                    propagate=False,
                    space="default",
                )
                old_chunks_signaled += len(recs)
            latest_recs = await rag.emit_source_signal(
                latest_doc_key,
                SIGNAL_CHANNEL,
                1.0,
                spec=recency_spec,
                propagate=False,
                space="default",
            )
            latest_chunks_signaled = len(latest_recs)

            full_row, _ = await run_and_grade(
                "signals_full_chunk_and_rel",
                QueryParam(
                    mode="mix",
                    top_k=args.top_k,
                    max_total_tokens=None,
                    max_entity_tokens=None,
                    max_relation_tokens=None,
                    space="default",
                    hl_keywords=hl,
                    ll_keywords=ll,
                    signal_channel=SIGNAL_CHANNEL,
                    signal_weight=SIGNAL_WEIGHT,
                    min_signal=MIN_SIGNAL,
                    include_signals_in_context=True,
                ),
            )

            result: Dict[str, Any] = {
                "completed": True,
                "idx": idx,
                "question_id": qid,
                "is_abstention": "_abs" in qid,
                "question_date": q_date,
                "question": question,
                "gold": gold,
                "sessions": len(sessions),
                "session_doc_keys": session_doc_keys,
                "graph_stats": {
                    "chunks": len(all_docs),
                    "entities": len(all_ents),
                    "relations": len(all_rels),
                    "old_relations_signaled": old_rel_emitted,
                    "latest_relations_signaled": latest_rel_emitted,
                    "old_chunks_signaled": old_chunks_signaled,
                    "latest_chunks_signaled": latest_chunks_signaled,
                },
                "keywords": {"high_level": hl, "low_level": ll},
                "index_seconds": round(idx_s, 2),
                "rank_neutrality": rank_neutrality,
                "arms": {
                    "baseline": base_row,
                    "signals_neutral": neut_row,
                    "signals_relation_only": rel_only_row,
                    "signals_full_chunk_and_rel": full_row,
                },
                "usage": inst_ledger.snapshot(),
            }
            ckpt_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(
                f"[{idx + 1:02d}/{total}] {qid} (C={len(all_docs)}, E={len(all_ents)}, R={len(all_rels)}, {idx_s:.0f}s) | "
                f"base={'OK' if base_row['correct'] else 'XX'}({base_row['stale_chunks']}/{base_row['total_chunks']}) "
                f"neut={'OK' if neut_row['correct'] else 'XX'} "
                f"rel={'OK' if rel_only_row['correct'] else 'XX'}({rel_only_row['stale_chunks']}/{rel_only_row['total_chunks']}) "
                f"full={'OK' if full_row['correct'] else 'XX'}({full_row['stale_chunks']}/{full_row['total_chunks']}) | "
                f"rank_neut={rank_neutrality['exact_all']} | "
                f"inst=${inst_ledger.total_usd:.4f} live=${live_ledger.total_usd:.4f}",
                flush=True,
            )
            return result
        finally:
            _ACTIVE_INST_LEDGER.reset(token)
            try:
                if not args.keep_realms:
                    async with drop_lock:
                        await rag.store.client.drop_realm(realm, cascade=True)
            finally:
                await rag.close()


def aggregate_and_write_reports(
    rows: List[Dict[str, Any]],
    args: argparse.Namespace,
    total_wall_s: float,
) -> Dict[str, Any]:
    rows_sorted = sorted(rows, key=lambda r: r["idx"])
    n = len(rows_sorted)

    # Aggregate exact spend across all completed instances (resume-safe)
    total_ledger = UsageLedger()
    for r in rows_sorted:
        total_ledger.merge_snapshot(r.get("usage") or {})

    base_scores = [bool(r["arms"]["baseline"]["correct"]) for r in rows_sorted]
    base_acc = sum(base_scores) / max(1, n)

    arm_summary: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        arm_rows = [r["arms"][arm] for r in rows_sorted]
        sc = [bool(a["correct"]) for a in arm_rows]
        correct = sum(sc)
        acc = correct / max(1, n)
        better = sum(1 for b, a in zip(base_scores, sc) if a and not b)
        worse = sum(1 for b, a in zip(base_scores, sc) if b and not a)
        unchanged = n - better - worse
        mcnemar_p = 1.0 if arm == "baseline" else exact_mcnemar_p(better, worse)

        stale_rates = [float(a["stale_chunk_rate"]) for a in arm_rows]
        macro_stale = sum(stale_rates) / max(1, len(stale_rates))
        tot_stale_chunks = sum(int(a["stale_chunks"]) for a in arm_rows)
        tot_ret_chunks = sum(int(a["total_chunks"]) for a in arm_rows)
        micro_stale = tot_stale_chunks / max(1, tot_ret_chunks)
        avg_chunks = tot_ret_chunks / max(1, n)
        avg_stale_chunks = tot_stale_chunks / max(1, n)
        avg_q_s = sum(float(a["query_seconds"]) for a in arm_rows) / max(1, n)

        arm_summary[arm] = {
            "correct": correct,
            "total": n,
            "accuracy": round(acc, 4),
            "delta_vs_baseline": round(acc - base_acc, 4),
            "better": better,
            "worse": worse,
            "unchanged": unchanged,
            "mcnemar_p_vs_baseline": round(mcnemar_p, 6),
            "stale_chunk_contamination_macro": round(macro_stale, 4),
            "stale_chunk_contamination_micro": round(micro_stale, 4),
            "total_stale_chunks": tot_stale_chunks,
            "total_retrieved_chunks": tot_ret_chunks,
            "avg_stale_chunks": round(avg_stale_chunks, 2),
            "avg_retrieved_chunks": round(avg_chunks, 2),
            "avg_query_seconds": round(avg_q_s, 2),
        }

    # Head-to-head McNemar comparison: v1.26 (full) vs v1.25 (relation_only)
    rel_scores = [bool(r["arms"]["signals_relation_only"]["correct"]) for r in rows_sorted]
    full_scores = [bool(r["arms"]["signals_full_chunk_and_rel"]["correct"]) for r in rows_sorted]
    full_vs_rel_better = sum(1 for r_ok, f_ok in zip(rel_scores, full_scores) if f_ok and not r_ok)
    full_vs_rel_worse = sum(1 for r_ok, f_ok in zip(rel_scores, full_scores) if r_ok and not f_ok)
    full_vs_rel = {
        "better": full_vs_rel_better,
        "worse": full_vs_rel_worse,
        "unchanged": n - full_vs_rel_better - full_vs_rel_worse,
        "delta": round((sum(full_scores) - sum(rel_scores)) / max(1, n), 4),
        "mcnemar_p": round(exact_mcnemar_p(full_vs_rel_better, full_vs_rel_worse), 6),
    }

    # Exact rank neutrality (signals_neutral vs baseline)
    exact_all_cnt = sum(1 for r in rows_sorted if r["rank_neutrality"]["exact_all"])
    chunks_neut_cnt = sum(1 for r in rows_sorted if r["rank_neutrality"]["chunks_exact"])
    ents_neut_cnt = sum(1 for r in rows_sorted if r["rank_neutrality"]["entities_exact"])
    rels_neut_cnt = sum(1 for r in rows_sorted if r["rank_neutrality"]["relations_exact"])
    rank_neutrality_summary = {
        "exact_all_count": exact_all_cnt,
        "exact_all_rate": round(exact_all_cnt / max(1, n), 4),
        "chunks_exact_count": chunks_neut_cnt,
        "chunks_exact_rate": round(chunks_neut_cnt / max(1, n), 4),
        "entities_exact_count": ents_neut_cnt,
        "entities_exact_rate": round(ents_neut_cnt / max(1, n), 4),
        "relations_exact_count": rels_neut_cnt,
        "relations_exact_rate": round(rels_neut_cnt / max(1, n), 4),
        "total": n,
    }

    # Per-judge agreement across all n * 4 answers
    all_arm_answers = [r["arms"][arm] for r in rows_sorted for arm in ARMS]
    judge_agreement: Dict[str, Dict[str, Any]] = {}
    for jname in args.judges:
        cast = [
            (bool(a["correct"]), bool(a["votes"][jname]))
            for a in all_arm_answers
            if jname in (a.get("votes") or {})
        ]
        agree = sum(1 for maj, v in cast if maj == v)
        judge_agreement[jname] = {
            "votes_cast": len(cast),
            "agree_with_panel": agree,
            "agreement_rate": round(agree / max(1, len(cast)), 4),
        }
    unanimous = sum(
        1
        for a in all_arm_answers
        if (a.get("votes") and len(set(a["votes"].values())) == 1)
    )

    # Diagnostic subtype breakdown (current_state vs historical_or_comparative vs abstention)
    hist_re = re.compile(
        r"\b(initially|previous|previously|before|earlier|former|first three months|"
        r"when i just started|more frequently than|increase or decrease|switch to more)\b",
        re.I,
    )
    # Note: '5a4f22c0' mentions 'previous company' as an identifier while asking where Rachel
    # is currently working; classify explicitly by question intent.
    current_override_qids = {"5a4f22c0", "ba61f0b9"}
    subtypes: Dict[str, List[Dict[str, Any]]] = {
        "current_state": [],
        "historical_or_comparative": [],
        "abstention": [],
    }
    for r in rows_sorted:
        qid = r["question_id"]
        if r.get("is_abstention"):
            subtypes["abstention"].append(r)
        elif qid not in current_override_qids and hist_re.search(r["question"]):
            subtypes["historical_or_comparative"].append(r)
        else:
            subtypes["current_state"].append(r)

    subtype_summary: Dict[str, Dict[str, Any]] = {}
    for st_name, st_rows in subtypes.items():
        st_n = len(st_rows)
        st_base = [bool(r["arms"]["baseline"]["correct"]) for r in st_rows]
        st_entry: Dict[str, Any] = {"n": st_n, "arms": {}}
        for arm in ARMS:
            st_sc = [bool(r["arms"][arm]["correct"]) for r in st_rows]
            st_ok = sum(st_sc)
            st_better = sum(1 for b, a in zip(st_base, st_sc) if a and not b)
            st_worse = sum(1 for b, a in zip(st_base, st_sc) if b and not a)
            st_stale = sum(float(r["arms"][arm]["stale_chunk_rate"]) for r in st_rows) / max(1, st_n)
            st_entry["arms"][arm] = {
                "correct": st_ok,
                "accuracy": round(st_ok / max(1, st_n), 4),
                "better": st_better,
                "worse": st_worse,
                "mcnemar_p_vs_baseline": round(
                    1.0 if arm == "baseline" else exact_mcnemar_p(st_better, st_worse), 6
                ),
                "stale_chunk_contamination_macro": round(st_stale, 4),
            }
        subtype_summary[st_name] = st_entry

    pg_ver = importlib.metadata.version("post-graph")
    cost_snap = total_ledger.snapshot()
    report: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": "LongMemEval knowledge-update Full 78-Instance Paired Signals Ablation",
        "stack": {"post_graph": pg_ver, "post_graph_rag": PGR_VERSION},
        "models": {
            "extraction_and_synthesis": args.model,
            "auxiliary_keywords": args.aux_model,
            "embedding": args.embedding_model,
            "embedding_dim": args.embedding_dim,
            "judge_panel": list(args.judges),
        },
        "config": {
            "mode": "mix",
            "top_k": args.top_k,
            "chunk_chars": args.chunk_chars,
            "gleaning_passes": args.gleaning_passes,
            "max_total_tokens": None,
            "max_entity_tokens": None,
            "max_relation_tokens": None,
            "reasoning_cap": None,
            "signal_channel": SIGNAL_CHANNEL,
            "signal_weight": SIGNAL_WEIGHT,
            "min_signal": MIN_SIGNAL,
        },
        "instances_completed": n,
        "total_answers_graded": len(all_arm_answers),
        "total_sessions": sum(int(r["sessions"]) for r in rows_sorted),
        "total_chunks": sum(int(r["graph_stats"]["chunks"]) for r in rows_sorted),
        "total_entities": sum(int(r["graph_stats"]["entities"]) for r in rows_sorted),
        "total_relations": sum(int(r["graph_stats"]["relations"]) for r in rows_sorted),
        "wall_seconds": round(total_wall_s, 1),
        "cost_and_usage": cost_snap,
        "summary": arm_summary,
        "full_vs_relation_only": full_vs_rel,
        "rank_neutrality": rank_neutrality_summary,
        "judge_agreement": judge_agreement,
        "panel_unanimous_count": unanimous,
        "panel_unanimous_rate": round(unanimous / max(1, len(all_arm_answers)), 4),
        "diagnostic_subtypes": subtype_summary,
        "instances": rows_sorted,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / args.out_json
    md_path = REPORTS_DIR / args.out_md
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    rn = rank_neutrality_summary
    lines = [
        "# Paper #2: Full 78-Instance LongMemEval `knowledge-update` Paired Signals Ablation",
        "",
        f"* **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"* **Stack:** `post-graph=={pg_ver}`, `post-graph-rag=={PGR_VERSION}`, PostgreSQL 18 (`schema_per_realm=True`)",
        f"* **Models (OpenRouter via LiteLLM):** extraction & synthesis `{args.model}` (full reasoning, unlimited context), auxiliary keywords `{args.aux_model}`, embeddings `{args.embedding_model}` ({args.embedding_dim}-d)",
        f"* **Independent 3-Judge Majority Panel:** `{', '.join(args.judges)}` (Gemini excluded from jury)",
        f"* **Scope:** `{n}/78` `knowledge-update` instances from `evaluation/longmemeval/oracle.json` ({report['total_sessions']} sessions, {report['total_chunks']} chunks, {report['total_entities']} entities, {report['total_relations']} relations; `{len(all_arm_answers)}` graded answers)",
        f"* **Retrieval Config:** `mode='mix'`, `top_k={args.top_k}`, `chunk_chars={args.chunk_chars}`, `gleaning_passes={args.gleaning_passes}`, `max_total_tokens=None`, `signal_channel='{SIGNAL_CHANNEL}'`, `signal_weight={SIGNAL_WEIGHT}`, `min_signal={MIN_SIGNAL}`",
        f"* **Wall Time & Exact OpenRouter Spend:** `{report['wall_seconds']}s`, **`${cost_snap['total_usd']:.4f}` USD** ({cost_snap['calls']} API calls, {cost_snap['prompt_tokens']:,} prompt tokens, {cost_snap['completion_tokens']:,} completion tokens)",
        "",
        "## Headline 4-Arm Paired Ablation (All 78 `knowledge-update` Instances)",
        "",
        "| Arm | Correct / Total | Accuracy | Delta vs Baseline | +Better / -Worse / =Unchanged | Exact McNemar p | Stale-Session Chunk Contamination (Macro / Micro) | Avg Stale / Total Chunks |",
        "| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        s = arm_summary[arm]
        delta_s = "baseline" if arm == "baseline" else f"{s['delta_vs_baseline'] * 100:+.2f} pts"
        bwu_s = "-" if arm == "baseline" else f"+{s['better']} / -{s['worse']} / ={s['unchanged']}"
        p_s = "-" if arm == "baseline" else f"{s['mcnemar_p_vs_baseline']:.4f}"
        contam_s = (
            f"{s['stale_chunk_contamination_macro'] * 100:.2f}% / "
            f"{s['stale_chunk_contamination_micro'] * 100:.2f}%"
        )
        lines.append(
            f"| `{arm}` | {s['correct']} / {s['total']} | **{s['accuracy'] * 100:.2f}%** "
            f"| {delta_s} | {bwu_s} | {p_s} | {contam_s} "
            f"| {s['avg_stale_chunks']:.2f} / {s['avg_retrieved_chunks']:.2f} |"
        )

    lines.extend([
        "",
        f"* **Head-to-head `signals_full_chunk_and_rel` (v1.26) vs `signals_relation_only` (v1.25):** "
        f"`{full_vs_rel['delta'] * 100:+.2f} pts` (`+{full_vs_rel['better']} / -{full_vs_rel['worse']} / ={full_vs_rel['unchanged']}`, "
        f"exact two-sided McNemar `p = {full_vs_rel['mcnemar_p']:.4f}`).",
        "",
        "## Exact Zero-Signal Rank Neutrality (`signals_neutral` vs `baseline`)",
        "",
        "| Retrieval Channel | Identical Ordering Rate | Exact Match Count |",
        "| :--- | ---: | ---: |",
        f"| **All 3 Channels Combined (Chunks + Entities + Relations)** | **{rn['exact_all_rate'] * 100:.2f}%** | {rn['exact_all_count']} / {rn['total']} |",
        f"| Document Chunks (`chunk_id` order) | {rn['chunks_exact_rate'] * 100:.2f}% | {rn['chunks_exact_count']} / {rn['total']} |",
        f"| Entities (`entity_name` order) | {rn['entities_exact_rate'] * 100:.2f}% | {rn['entities_exact_count']} / {rn['total']} |",
        f"| Graph Relations (triple order) | {rn['relations_exact_rate'] * 100:.2f}% | {rn['relations_exact_count']} / {rn['total']} |",
        "",
        "## Diagnostic Breakdown by Question Intent (Same 78 Runs, Unfiltered)",
        "",
        "LongMemEval's `knowledge-update` split mixes current-state update queries with historical/comparative queries asking about the *previous* value (or comparing old vs new) and `_abs` abstention queries. Because hard `min_signal=-0.2` suppresses older sessions at query time, this diagnostic slice separates current-state updates from historical/comparative queries that intentionally require older sessions (demonstrating why `min_signal` is query-time opt-in and non-destructive).",
        "",
        "| Subtype | N | `baseline` | `signals_neutral` | `signals_relation_only` (v1.25) | `signals_full_chunk_and_rel` (v1.26) | Full vs Base McNemar p |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for st_name in ("current_state", "historical_or_comparative", "abstention"):
        st = subtype_summary[st_name]
        st_n = st["n"]
        sa = st["arms"]
        lines.append(
            f"| `{st_name}` | {st_n} "
            f"| {sa['baseline']['correct']}/{st_n} ({sa['baseline']['accuracy'] * 100:.1f}%) "
            f"| {sa['signals_neutral']['correct']}/{st_n} ({sa['signals_neutral']['accuracy'] * 100:.1f}%) "
            f"| {sa['signals_relation_only']['correct']}/{st_n} ({sa['signals_relation_only']['accuracy'] * 100:.1f}%) "
            f"| **{sa['signals_full_chunk_and_rel']['correct']}/{st_n} ({sa['signals_full_chunk_and_rel']['accuracy'] * 100:.1f}%)** "
            f"| {sa['signals_full_chunk_and_rel']['mcnemar_p_vs_baseline']:.4f} |"
        )

    lines.extend([
        "",
        f"## Independent 3-Judge Panel Inter-Rater Agreement (All {len(all_arm_answers)} Answers)",
        "",
        f"* **Unanimous 3/3 Panel Agreement:** `{unanimous}/{len(all_arm_answers)}` (`{report['panel_unanimous_rate'] * 100:.2f}%`)",
        "",
        "| Judge Model | Votes Cast | Agreement with Panel Majority |",
        "| :--- | ---: | ---: |",
    ])
    for jname, jstat in judge_agreement.items():
        lines.append(
            f"| `{jname}` | {jstat['votes_cast']} | {jstat['agree_with_panel']}/{jstat['votes_cast']} "
            f"({jstat['agreement_rate'] * 100:.2f}%) |"
        )

    lines.extend([
        "",
        "## Exact OpenRouter USD Spend Breakdown",
        "",
        "| Model | Exact USD Spend |",
        "| :--- | ---: |",
    ])
    for m_name, m_usd in cost_snap["by_model_usd"].items():
        lines.append(f"| `{m_name}` | `${m_usd:.4f}` |")
    lines.append(f"| **Total** | **`${cost_snap['total_usd']:.4f}`** |")

    lines.extend([
        "",
        "## Per-Instance Results (All 78 Instances)",
        "",
        "| # | QID | Base | Neut | Rel-Only | Full (Rel+Chunk) | Rank Neut | Base Stale | Full Stale | Question |",
        "| ---: | :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | :--- |",
    ])
    for r in rows_sorted:
        a = r["arms"]
        q_clean = r["question"].replace("|", "/").replace("\n", " ")[:72]
        lines.append(
            f"| {r['idx'] + 1} | `{r['question_id']}` "
            f"| {'PASS' if a['baseline']['correct'] else 'FAIL'} "
            f"| {'PASS' if a['signals_neutral']['correct'] else 'FAIL'} "
            f"| {'PASS' if a['signals_relation_only']['correct'] else 'FAIL'} "
            f"| {'PASS' if a['signals_full_chunk_and_rel']['correct'] else 'FAIL'} "
            f"| {'YES' if r['rank_neutrality']['exact_all'] else 'NO'} "
            f"| {a['baseline']['stale_chunks']}/{a['baseline']['total_chunks']} "
            f"| {a['signals_full_chunk_and_rel']['stale_chunks']}/{a['signals_full_chunk_and_rel']['total_chunks']} "
            f"| {q_clean} |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote reports:\n  {json_path}\n  {md_path}", flush=True)
    return report


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full 78-instance LongMemEval knowledge-update paired Signals ablation."
    )
    parser.add_argument("--api-base", default=os.environ.get("OPENAI_API_BASE", DEFAULT_API_BASE))
    parser.add_argument("--db-uri", default=os.environ.get("POSTGRES_URI", DEFAULT_DB_URI))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--aux-model", default=DEFAULT_AUX_MODEL)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--embedding-dim", type=int, default=DEFAULT_EMBED_DIM)
    parser.add_argument("--judges", nargs="+", default=DEFAULT_JUDGES)
    parser.add_argument("--inst-concurrency", type=int, default=6)
    parser.add_argument("--api-concurrency", type=int, default=14)
    parser.add_argument("--judge-concurrency", type=int, default=16)
    parser.add_argument("--chunk-concurrency", type=int, default=3)
    parser.add_argument("--chunk-chars", type=int, default=4000)
    parser.add_argument("--gleaning-passes", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=14)
    parser.add_argument("--limit", type=int, default=0, help="0 means all 78 instances")
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--keep-realms", action="store_true", default=False)
    parser.add_argument("--out-json", default="paper2_lme_ku_signals_gemini36.json")
    parser.add_argument("--out-md", default="paper2_lme_ku_signals_gemini36.md")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LITELLM_API_KEY") or ""
    if not api_key:
        raise SystemExit("OPENAI_API_KEY (or LITELLM_API_KEY) must be set in environment.")

    if args.model in args.judges:
        raise SystemExit(f"Answering model {args.model} must be excluded from judge panel.")

    raw_data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    ku_instances = [d for d in raw_data if d.get("question_type") == "knowledge-update"]
    if args.limit > 0:
        ku_instances = ku_instances[: args.limit]

    live_ledger = UsageLedger()

    def on_judge_usage(ev: Any) -> None:
        live_ledger.record_event(ev)
        inst_l = _ACTIVE_INST_LEDGER.get()
        if inst_l is not None:
            inst_l.record_event(ev)

    judges: List[Tuple[str, LLMService]] = []
    for jname in args.judges:
        j_llm = LLMService(
            RAGConfig(
                api_base=args.api_base,
                api_key=api_key,
                model=jname,
                embedding_model=args.embedding_model,
                embedding_dim=args.embedding_dim,
                max_retries=15,
                retry_deadline_secs=600,
                on_usage=on_judge_usage,
            )
        )
        judges.append((jname, j_llm))

    inst_sem = asyncio.Semaphore(args.inst_concurrency)
    api_sem = asyncio.Semaphore(args.api_concurrency)
    judge_sem = asyncio.Semaphore(args.judge_concurrency)
    drop_lock = asyncio.Lock()
    run_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    print(
        f"=== Paper #2 LongMemEval knowledge-update Paired Signals Ablation ===\n"
        f"  Instances={len(ku_instances)} | Model={args.model} | Aux={args.aux_model} | Embed={args.embedding_model}\n"
        f"  Judges={args.judges}\n"
        f"  Concurrency: inst={args.inst_concurrency}, api={args.api_concurrency}, "
        f"judge={args.judge_concurrency}, chunks={args.chunk_concurrency}\n"
        f"  Retrieval: mode=mix, top_k={args.top_k}, chunk_chars={args.chunk_chars}, "
        f"gleaning={args.gleaning_passes}, unlimited tokens, full reasoning\n"
        f"  Signals: channel={SIGNAL_CHANNEL}, weight={SIGNAL_WEIGHT}, min_signal={MIN_SIGNAL}",
        flush=True,
    )

    t0 = time.perf_counter()
    tasks = [
        asyncio.create_task(
            evaluate_instance(
                i,
                len(ku_instances),
                inst,
                args=args,
                api_key=api_key,
                judges=judges,
                inst_sem=inst_sem,
                api_sem=api_sem,
                judge_sem=judge_sem,
                drop_lock=drop_lock,
                live_ledger=live_ledger,
                run_tag=run_tag,
            )
        )
        for i, inst in enumerate(ku_instances)
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    completed: List[Dict[str, Any]] = []
    failed: List[Tuple[str, str]] = []
    for inst, res in zip(ku_instances, results):
        if isinstance(res, Exception):
            qid = str(inst["question_id"])
            failed.append((qid, f"{type(res).__name__}: {res}"))
            print(f"  [ERROR] {qid}: {type(res).__name__}: {res}", flush=True)
        else:
            completed.append(res)

    total_wall_s = time.perf_counter() - t0
    report = aggregate_and_write_reports(completed, args, total_wall_s)

    print("\n=== FINAL 78-INSTANCE LONGMEMEVAL KNOWLEDGE-UPDATE SUMMARY ===", flush=True)
    for arm in ARMS:
        s = report["summary"][arm]
        print(
            f"  {arm:28s}: {s['correct']:2d}/{s['total']} ({s['accuracy'] * 100:5.2f}%) "
            f"[delta {s['delta_vs_baseline'] * 100:+6.2f} pts, +{s['better']}/-{s['worse']}/={s['unchanged']}, "
            f"p={s['mcnemar_p_vs_baseline']:.4f}, stale={s['stale_chunk_contamination_macro'] * 100:5.2f}%]",
            flush=True,
        )
    rn = report["rank_neutrality"]
    print(
        f"  Rank neutrality (all 3 ch.) : {rn['exact_all_count']}/{rn['total']} ({rn['exact_all_rate'] * 100:.2f}%)",
        flush=True,
    )
    print(
        f"  Exact Total Spend (all {len(completed)} inst): ${report['cost_and_usage']['total_usd']:.4f} "
        f"in {total_wall_s:.1f}s (failed={len(failed)})",
        flush=True,
    )
    if failed:
        print("  FAILED INSTANCES:", failed, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
