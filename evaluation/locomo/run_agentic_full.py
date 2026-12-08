"""Full 10-Conversation Agentic Multi-Step LoCoMo Benchmark (All 1,986 QAs, 3-Judge Panel).

Evaluates `post-graph-rag` using `GraphRAG.agentic_query()` (iterative
plan -> retrieve -> critique -> refine loop over PostgreSQL + pgvector) across
ALL 10 official Snap Research LoCoMo conversations (272 sessions, 1,986 QAs)
with:
- Unlimited context tokens (no silent passage truncation) and full reasoning.
- Shared image descriptions (`blip_caption`) preserved in session text.
- Exact calendar weekday headers (`Monday, 8 May 2023 (2023-05-08)`) for
  accurate relative-date arithmetic.
- Independent 3-model majority judge panel (excluding the answering model).
- Zero raw SQL: strictly post-graph-rag and post-graph APIs.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import json
import os
import re
import string
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from post_graph_rag import DocumentMetadata, GraphRAG, QueryParam, RAGConfig
from post_graph_rag import __version__ as PGR_VERSION
from post_graph_rag.llm import LLMService

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCOMO_DIR = Path(__file__).resolve().parent
DATA_FILE = LOCOMO_DIR / "locomo10.json"
REPORTS_DIR = REPO_ROOT / "reports"
CKPT_DIR = REPORTS_DIR / "locomo_agentic_checkpoints"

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

FALLBACK_RATES: Dict[str, Tuple[float, float]] = {
    "google/gemini-3.6-flash": (0.75e-6, 3.75e-6),
    "openai/gpt-oss-120b": (0.03e-6, 0.19e-6),
    "deepseek/deepseek-v4.1-flash-1017": (0.036e-6, 0.50e-6),
    "qwen/qwen3.8-flash": (0.11e-6, 0.38e-6),
    "google/gemini-embedding-001": (0.15e-6, 0.0),
}

CAT_NAMES = {
    1: "Multi-Hop",
    2: "Temporal",
    3: "Open-Domain",
    4: "Single-Hop",
    5: "Adversarial",
}

LOCOMO_EXTRACTION_PROMPT = """You are extracting a temporal knowledge graph from a multi-session conversation between two friends (including descriptions of any shared images in brackets like '[Shared image: ...]').

Extract ENTITIES (always preserving exact speaker names plus places, events, books, activities, hobbies, organizations, jobs, pets, objects in shared photos, and dates) and TRIPLES capturing concrete facts, actions, plans, preferences, shared image contents, and dates attributed to the CORRECT speaker.

RULES:
1. NEVER mix up who did what. Every action, hobby, book, event, photo, or plan must attach to the exact speaker who stated or shared it.
2. DATES ARE MANDATORY. Every conversation begins with '[Conversation on <Weekday>, <Day> <Month> <Year> (<YYYY-MM-DD>, ...)]'. Put the resolved ISO date (YYYY-MM-DD) in `valid_from` on every triple. Resolve relative time phrases using the exact calendar weekday in the header (for example, 'last Fri' during a conversation on Saturday, 15 July 2023 is 2023-07-14; 'yesterday' on 8 May 2023 is 2023-05-07; 'last year' in 2023 is 2022).
3. Capture details inside '[Shared image: ...]' annotations as concrete facts about what the speaker made, painted, visited, or showed.
4. Keep predicates crisp and readable: 'attended', 'painted', 'made', 'read_book', 'researched', 'ran', 'plans_to', 'is_identity', 'has_children', 'visited', 'likes', 'moved_from', 'works_as', 'signed_up_for', 'shared_photo_of'.

Return strictly the required JSON structure."""

LOCOMO_JUDGE_PROMPT = """You are grading an answer against the official LoCoMo reference answer.

Mark CORRECT if the candidate answer conveys the same core factual information as the reference answer (minor wording differences, concise phrasing, or extra accurate context are fine). Mark INCORRECT if it contradicts the reference, attributes the fact to the wrong speaker, omits essential items required by the reference, or refuses when the reference has an answer.

Question: {question}
Reference answer: {gold}
Candidate answer: {answer}

Reply with exactly one word: CORRECT or INCORRECT."""

LOCOMO_ADV_JUDGE_PROMPT = """You are grading an ADVERSARIAL false-premise question from LoCoMo.
In this question, the premise swaps speakers or asks about something that did NOT happen to the named person. The false/trap answer is listed below.

Mark CORRECT if the candidate answer refuses/abstains, states there is no information for the named person, OR corrects the false premise by pointing out it was the OTHER speaker who did it.
Mark INCORRECT if the candidate blindly accepts the false premise and asserts the trap answer as true for the named person.

Question: {question}
Trap (false) answer: {trap}
Candidate answer: {answer}

Reply with exactly one word: CORRECT or INCORRECT."""

AGENTIC_ANSWER_INSTRUCTIONS = (
    "Follow these precision rules:\n"
    "- Multi-item / multi-hop questions (activities, books, events, symbols, hobbies, traits): scan EVERY retrieved session (including '[Shared image: ...]' descriptions) and list ALL distinct items mentioned for that speaker.\n"
    "- Temporal questions: use the exact calendar weekday in each '[Conversation on <Weekday>, <Date> (<YYYY-MM-DD>)]' header to resolve relative expressions accurately (for example, if a speaker says 'last Friday' on Saturday, 15 July 2023, that is Friday, 14 July 2023, i.e. 'the Friday before 15 July 2023'). State both the exact resolved date/year and the relative phrasing when helpful.\n"
    "- Hypothetical, likelihood, or character-inference questions ('Would X...', 'What traits...', 'What job might X pursue...'): make a direct, grounded inference ('Likely yes/no, because...' or concrete traits/roles supported by their experiences) rather than refusing.\n"
    "- Attribution / false-premise check: verify carefully which speaker performed the action. Only state an action is unsupported or misattributed when the question swaps speakers or asks about a concrete event that never happened to the named person."
)


class UsageLedger:
    """Async-safe usage and USD spend ledger (reporting only, no cap)."""

    def __init__(self) -> None:
        self.total_usd = 0.0
        self.by_model_usd: Dict[str, float] = defaultdict(float)
        self.by_op_usd: Dict[str, float] = defaultdict(float)
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0

    def record_event(self, ev: Any) -> None:
        model = str(getattr(ev, "model_served", None) or getattr(ev, "model_requested", None) or "unknown")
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


def format_session_header(date_time: str) -> str:
    """Parse LoCoMo timestamp like '1:56 pm on 8 May, 2023' with exact calendar weekday."""
    raw = str(date_time or "").strip()
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})", raw)
    if m:
        day_s, mon_s, yr_s = m.group(1), m.group(2), m.group(3)
        for fmt in ("%d %B %Y", "%d %b %Y"):
            try:
                dt = datetime.strptime(f"{day_s} {mon_s} {yr_s}", fmt)
                weekday = dt.strftime("%A")
                iso = dt.strftime("%Y-%m-%d")
                return f"[Conversation on {weekday}, {day_s} {dt.strftime('%B')} {yr_s} ({iso}; {raw})]"
            except ValueError:
                continue
    return f"[Conversation on {raw}]"


def render_locomo_session(turns: List[Dict[str, Any]], date_time: str) -> str:
    lines = [format_session_header(date_time)]
    for t in turns:
        spk = t.get("speaker", "Speaker")
        txt = (t.get("text") or "").strip()
        cap = (t.get("blip_caption") or "").strip()
        if txt and cap:
            lines.append(f"{spk}: {txt} [Shared image: {cap}]")
        elif txt:
            lines.append(f"{spk}: {txt}")
        elif cap:
            lines.append(f"{spk}: [Shared image: {cap}]")
    return "\n".join(lines)


def normalize_text(s: str) -> List[str]:
    s = str(s or "").lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return [t for t in re.split(r"\s+", s) if t and t not in ("a", "an", "the")]


def token_f1(pred: str, gold: str) -> float:
    p_toks = normalize_text(pred)
    g_toks = normalize_text(gold)
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def parse_verdict(raw: str) -> Optional[bool]:
    txt = str(raw or "").strip().upper()
    if "INCORRECT" in txt:
        return False
    if "CORRECT" in txt:
        return True
    return None


async def judge_answer_panel(
    judges: List[Tuple[str, LLMService]],
    q_obj: Dict[str, Any],
    answer: str,
    judge_sem: asyncio.Semaphore,
) -> Tuple[bool, Dict[str, bool], float]:
    cat = int(q_obj["category"])
    if cat == 5:
        trap = str(q_obj.get("adversarial_answer", ""))
        prompt = LOCOMO_ADV_JUDGE_PROMPT.format(
            question=q_obj["question"], trap=trap, answer=answer
        )
        f1 = 0.0
    else:
        gold = str(q_obj.get("answer", ""))
        prompt = LOCOMO_JUDGE_PROMPT.format(
            question=q_obj["question"], gold=gold, answer=answer
        )
        f1 = round(token_f1(answer, gold), 4)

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
                        print(f"  [judge warn] {j_name}: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
        return j_name, None

    pairs = await asyncio.gather(*(call_one(n, llm) for n, llm in judges))
    votes: Dict[str, bool] = {n: v for n, v in pairs if v is not None}
    ok = (sum(1 for v in votes.values() if v) > (len(votes) / 2.0)) if votes else False
    if cat == 5:
        f1 = 1.0 if ok else 0.0
    return ok, votes, f1


async def evaluate_conversation(
    conv_idx: int,
    conv_obj: Dict[str, Any],
    *,
    args: argparse.Namespace,
    api_key: str,
    judges: List[Tuple[str, LLMService]],
    api_sem: asyncio.Semaphore,
    judge_sem: asyncio.Semaphore,
    conv_sem: asyncio.Semaphore,
    drop_lock: asyncio.Lock,
    ledger: UsageLedger,
) -> Dict[str, Any]:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"conv_{conv_idx:02d}.json"
    cached: Dict[str, Any] = {}
    if args.resume and ckpt_path.exists():
        cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if cached.get("completed") is True:
            s = cached["summary"]
            print(
                f"[Conv {conv_idx}] Resumed complete checkpoint: "
                f"{s['correct']}/{s['total_questions']} ({100.0 * s['correct'] / max(1, s['total_questions']):.1f}%)",
                flush=True,
            )
            return cached

    def save_ckpt(payload: Dict[str, Any]) -> None:
        ckpt_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    async with conv_sem:
        run_tag = cached.get("run_tag") or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        realm = cached.get("realm") or f"locomo_ag_c{conv_idx}_{run_tag}"
        space = f"conv_{conv_idx}"

        conv = conv_obj["conversation"]
        sess_keys = sorted(
            [k for k in conv.keys() if k.startswith("session_") and not k.endswith("_date_time")],
            key=lambda x: int(x.split("_")[1]),
        )
        questions: List[Dict[str, Any]] = list(conv_obj["qa"])
        if args.max_qa_per_conv > 0:
            questions = questions[: args.max_qa_per_conv]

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
            pool_min_size=2,
            pool_max_size=12,
            gleaning_passes=args.gleaning_passes,
            max_concurrent_chunks=args.chunk_concurrency,
            chunk_chars=4500,
            embed_relations=True,
            merge_strategy="rrf",
            extraction_prompt=LOCOMO_EXTRACTION_PROMPT,
            max_retries=20,
            retry_deadline_secs=900,
            on_usage=ledger.record_event,
        )
        rag = GraphRAG(cfg)
        await rag.initialize()

        try:
            existing_docs = await rag.store.client.get_vertices("documents", realm, space=space)
            t_idx = time.perf_counter()
            if len(existing_docs) >= len(sess_keys):
                ents = await rag.store.client.get_vertices("entities", realm, space=space)
                rels = await rag.store.client.get_edges("relations", realm, space=space)
                idx_s = float(cached.get("timings_sec", {}).get("index", 0.0))
                print(
                    f"[Conv {conv_idx}] Reusing indexed realm '{realm}' ({len(existing_docs)} docs, "
                    f"{len(ents)} ents, {len(rels)} rels)",
                    flush=True,
                )
            else:
                print(
                    f"[Conv {conv_idx}] Indexing {len(sess_keys)} sessions with blip_caption + weekday headers "
                    f"(gleaning={args.gleaning_passes}, {len(questions)} QAs)...",
                    flush=True,
                )
                for sk in sess_keys:
                    dt_str = str(conv.get(f"{sk}_date_time", ""))
                    text = render_locomo_session(conv[sk], dt_str)
                    async with api_sem:
                        await rag.index_document(
                            text,
                            metadata=DocumentMetadata(
                                source=f"locomo/conv{conv_idx}/{sk}",
                                document=f"{sk}_{dt_str}",
                                category=sk,
                                space=space,
                            ),
                            space=space,
                        )
                idx_s = time.perf_counter() - t_idx
                ents = await rag.store.client.get_vertices("entities", realm, space=space)
                rels = await rag.store.client.get_edges("relations", realm, space=space)
                print(
                    f"[Conv {conv_idx}] Indexed {len(sess_keys)} sessions -> "
                    f"{len(ents)} entities, {len(rels)} relations in {idx_s:.1f}s "
                    f"(live spend=${ledger.total_usd:.2f})",
                    flush=True,
                )

            rows: List[Dict[str, Any]] = list(cached.get("details", [])) if args.resume else []
            t_q = time.perf_counter()

            async def run_one_q(idx: int, q: Dict[str, Any]) -> Dict[str, Any]:
                async with api_sem:
                    out = await rag.agentic_query(
                        q["question"],
                        QueryParam(
                            mode="mix",
                            top_k=args.top_k,
                            max_total_tokens=None,
                            max_entity_tokens=None,
                            max_relation_tokens=None,
                            space=space,
                        ),
                        max_steps=args.max_steps,
                        max_subqueries=args.max_subqueries,
                        answer_instructions=AGENTIC_ANSWER_INSTRUCTIONS,
                        chronological_chunks=True,
                    )
                ans = str(out.get("answer", "")).strip()
                trace = out.get("agentic_trace") or {}
                ok, votes, f1 = await judge_answer_panel(judges, q, ans, judge_sem)
                return {
                    "idx": idx,
                    "category": int(q["category"]),
                    "category_name": CAT_NAMES[int(q["category"])],
                    "question": q["question"],
                    "gold": str(q.get("answer", q.get("adversarial_answer", ""))),
                    "correct": ok,
                    "votes": votes,
                    "f1": f1,
                    "agentic_steps": int(trace.get("steps", 1)),
                    "chunks_used": int(trace.get("total_chunks", 0)),
                    "queries_executed": len(trace.get("queries_executed") or []),
                    "answer": ans[:1200],
                }

            batch_sz = 16
            for start in range(len(rows), len(questions), batch_sz):
                batch_coros = [
                    run_one_q(i, questions[i])
                    for i in range(start, min(start + batch_sz, len(questions)))
                ]
                rows.extend(await asyncio.gather(*batch_coros))
                save_ckpt({
                    "conv_idx": conv_idx,
                    "completed": False,
                    "run_tag": run_tag,
                    "realm": realm,
                    "sessions": len(sess_keys),
                    "entities": len(ents),
                    "relations": len(rels),
                    "timings_sec": {"index": round(idx_s, 1), "query": round(time.perf_counter() - t_q, 1)},
                    "summary": {
                        "total_questions": len(questions),
                        "completed_questions": len(rows),
                        "correct": sum(r["correct"] for r in rows),
                    },
                    "details": rows,
                })

            q_s = time.perf_counter() - t_q
            ok_tot = sum(r["correct"] for r in rows)
            avg_steps = sum(r["agentic_steps"] for r in rows) / max(1, len(rows))
            avg_chunks = sum(r["chunks_used"] for r in rows) / max(1, len(rows))
            cat14 = [r for r in rows if r["category"] in (1, 2, 3, 4)]
            c14_ok = sum(r["correct"] for r in cat14)

            conv_result = {
                "conv_idx": conv_idx,
                "completed": True,
                "run_tag": run_tag,
                "realm": realm,
                "sessions": len(sess_keys),
                "entities": len(ents),
                "relations": len(rels),
                "timings_sec": {"index": round(idx_s, 1), "query": round(q_s, 1)},
                "summary": {
                    "total_questions": len(rows),
                    "correct": ok_tot,
                    "accuracy": round(ok_tot / max(1, len(rows)), 4),
                    "cat14_n": len(cat14),
                    "cat14_correct": c14_ok,
                    "cat14_accuracy": round(c14_ok / max(1, len(cat14)), 4),
                    "avg_agentic_steps": round(avg_steps, 2),
                    "avg_chunks_used": round(avg_chunks, 2),
                },
                "details": rows,
            }
            save_ckpt(conv_result)
            print(
                f"[Conv {conv_idx}] DONE: All-5={ok_tot}/{len(rows)} ({100.0 * ok_tot / max(1, len(rows)):.1f}%) | "
                f"Cat1-4={c14_ok}/{len(cat14)} ({100.0 * c14_ok / max(1, len(cat14)):.1f}%) | "
                f"avg_steps={avg_steps:.2f}, avg_chunks={avg_chunks:.1f} in {q_s:.1f}s "
                f"(live spend=${ledger.total_usd:.2f})",
                flush=True,
            )

            if not args.keep_realms:
                async with drop_lock:
                    await rag.store.client.drop_realm(realm, cascade=True)
            return conv_result
        finally:
            await rag.close()


def aggregate_and_write_reports(
    conv_results: List[Dict[str, Any]],
    args: argparse.Namespace,
    ledger: UsageLedger,
    total_wall_s: float,
) -> Dict[str, Any]:
    all_rows = [r for cr in sorted(conv_results, key=lambda x: x["conv_idx"]) for r in cr["details"]]

    def stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(rows)
        ok = sum(r["correct"] for r in rows)
        return {
            "n": n,
            "correct": ok,
            "accuracy": round(ok / max(1, n), 4),
            "f1": round(sum(r["f1"] for r in rows) / max(1, n), 4),
            "avg_agentic_steps": round(sum(r["agentic_steps"] for r in rows) / max(1, n), 2),
            "avg_chunks_used": round(sum(r["chunks_used"] for r in rows) / max(1, n), 2),
        }

    overall_all5 = stats(all_rows)
    overall_cat14 = stats([r for r in all_rows if r["category"] in (1, 2, 3, 4)])
    by_category = {
        CAT_NAMES[cat]: stats([r for r in all_rows if r["category"] == cat])
        for cat in (1, 2, 3, 4, 5)
    }

    judge_agreement: Dict[str, Dict[str, Any]] = {}
    for jname in args.judges:
        cast = [(r["correct"], r["votes"][jname]) for r in all_rows if jname in r.get("votes", {})]
        agree = sum(1 for maj, v in cast if maj == v)
        judge_agreement[jname] = {
            "votes_cast": len(cast),
            "agree_with_panel": agree,
            "agreement_rate": round(agree / max(1, len(cast)), 4),
        }

    pg_ver = importlib.metadata.version("post-graph")
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": "LoCoMo Full 10-Conversation Agentic Multi-Step Benchmark (Snap Research locomo10.json)",
        "stack": {"post_graph": pg_ver, "post_graph_rag": PGR_VERSION},
        "models": {
            "answering_and_extraction": args.model,
            "auxiliary_planner_critic": args.aux_model,
            "embedding": args.embedding_model,
            "embedding_dim": args.embedding_dim,
            "judge_panel": args.judges,
        },
        "config": {
            "mode": "agentic_query",
            "max_steps": args.max_steps,
            "max_subqueries": args.max_subqueries,
            "top_k": args.top_k,
            "gleaning_passes": args.gleaning_passes,
            "token_cap": None,
            "reasoning_cap": None,
            "blip_caption_included": True,
            "calendar_weekday_headers": True,
        },
        "conversations_completed": len(conv_results),
        "total_sessions": sum(cr["sessions"] for cr in conv_results),
        "total_entities": sum(cr["entities"] for cr in conv_results),
        "total_relations": sum(cr["relations"] for cr in conv_results),
        "wall_seconds": round(total_wall_s, 1),
        "cost_and_usage": ledger.snapshot(),
        "overall_all5": overall_all5,
        "overall_cat1_to_4_mem0_slice": overall_cat14,
        "by_category": by_category,
        "judge_agreement": judge_agreement,
        "per_conversation": [
            {
                "conv_idx": cr["conv_idx"],
                "sessions": cr["sessions"],
                "entities": cr["entities"],
                "relations": cr["relations"],
                **cr["summary"],
                "timings_sec": cr["timings_sec"],
            }
            for cr in sorted(conv_results, key=lambda x: x["conv_idx"])
        ],
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / args.out_json
    md_path = REPORTS_DIR / args.out_md
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    o5 = overall_all5
    o4 = overall_cat14
    cost = report["cost_and_usage"]
    lines = [
        "# Full 10-Conversation Agentic LoCoMo Benchmark Report (`GraphRAG.agentic_query`)",
        "",
        f"* **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"* **Stack:** `post-graph=={pg_ver}`, `post-graph-rag=={PGR_VERSION}`, PostgreSQL 18 (`schema_per_realm=True`)",
        f"* **Models (OpenRouter via LiteLLM):** extraction & synthesis `{args.model}` (full reasoning, unlimited context), planner/critic `{args.aux_model}`, embeddings `{args.embedding_model}` ({args.embedding_dim}-d)",
        f"* **Agentic Search Loop:** `max_steps={args.max_steps}`, `max_subqueries={args.max_subqueries}`, `top_k={args.top_k}`, `gleaning_passes={args.gleaning_passes}`, `blip_caption` + calendar weekday headers",
        f"* **Independent 3-Judge Panel:** `{', '.join(args.judges)}` (Gemini excluded from jury)",
        f"* **Scope:** {report['conversations_completed']}/10 conversations, {report['total_sessions']} sessions, {o5['n']} QAs ({report['total_entities']} entities, {report['total_relations']} relations)",
        f"* **Wall Time & Exact Spend:** `{report['wall_seconds']}s`, **`${cost['total_usd']:.4f}` USD** (no budget cap)",
        "",
        "## Headline Accuracy",
        "",
        "| Benchmark Slice | N | Correct | Accuracy | Avg Agentic Steps | Avg Chunks Used |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| **All 5 Categories (Full Official LoCoMo)** | **{o5['n']}** | **{o5['correct']}** | **{o5['accuracy']*100:.2f}%** | {o5['avg_agentic_steps']} | {o5['avg_chunks_used']} |",
        f"| **Cat 1–4 Non-Adversarial (Mem0 / EverMemOS / Zep slice)** | **{o4['n']}** | **{o4['correct']}** | **{o4['accuracy']*100:.2f}%** | {o4['avg_agentic_steps']} | {o4['avg_chunks_used']} |",
        "",
        "## Breakdown by Official LoCoMo Category",
        "",
        "| Category | N | Correct | Accuracy | Avg Steps | Avg Chunks |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cname, cs in by_category.items():
        lines.append(
            f"| {cname} | {cs['n']} | {cs['correct']} | **{cs['accuracy']*100:.2f}%** | {cs['avg_agentic_steps']} | {cs['avg_chunks_used']} |"
        )
    lines.extend([
        "",
        "## 3-Judge Panel Inter-Rater Agreement",
        "",
        "| Judge Model | Votes Cast | Agreement with Panel Majority |",
        "| :--- | ---: | ---: |",
    ])
    for jname, jstat in judge_agreement.items():
        lines.append(
            f"| `{jname}` | {jstat['votes_cast']} | {jstat['agree_with_panel']}/{jstat['votes_cast']} ({jstat['agreement_rate']*100:.1f}%) |"
        )
    lines.extend([
        "",
        "## Per-Conversation Summary",
        "",
        "| Conv | Sessions | Entities | Relations | All-5 Accuracy | Cat 1–4 Accuracy | Avg Steps |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pc in report["per_conversation"]:
        lines.append(
            f"| {pc['conv_idx']} | {pc['sessions']} | {pc['entities']} | {pc['relations']} "
            f"| {pc['correct']}/{pc['total_questions']} ({pc['accuracy']*100:.1f}%) "
            f"| {pc['cat14_correct']}/{pc['cat14_n']} ({pc['cat14_accuracy']*100:.1f}%) "
            f"| {pc['avg_agentic_steps']} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote reports:\n  {json_path}\n  {md_path}", flush=True)
    return report


async def main() -> None:
    parser = argparse.ArgumentParser(description="Full 10-conv agentic LoCoMo benchmark (no token or budget cap).")
    parser.add_argument("--api-base", default=os.environ.get("OPENAI_API_BASE", DEFAULT_API_BASE))
    parser.add_argument("--db-uri", default=os.environ.get("POSTGRES_URI", DEFAULT_DB_URI))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--aux-model", default=DEFAULT_AUX_MODEL)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--embedding-dim", type=int, default=DEFAULT_EMBED_DIM)
    parser.add_argument("--judges", nargs="+", default=DEFAULT_JUDGES)
    parser.add_argument("--conv-concurrency", type=int, default=10)
    parser.add_argument("--api-concurrency", type=int, default=40)
    parser.add_argument("--judge-concurrency", type=int, default=40)
    parser.add_argument("--chunk-concurrency", type=int, default=6)
    parser.add_argument("--gleaning-passes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--max-subqueries", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=14)
    parser.add_argument("--max-convs", type=int, default=10)
    parser.add_argument("--max-qa-per-conv", type=int, default=0)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--keep-realms", action="store_true", default=False)
    parser.add_argument("--out-json", default="locomo_agentic_full_gemini36_openrouter.json")
    parser.add_argument("--out-md", default="locomo_agentic_full_gemini36_openrouter.md")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LITELLM_API_KEY") or ""
    if not api_key:
        raise SystemExit("OPENAI_API_KEY (or LITELLM_API_KEY) must be set in environment.")

    data = json.loads(DATA_FILE.read_text(encoding="utf-8"))[: args.max_convs]
    ledger = UsageLedger()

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
                on_usage=ledger.record_event,
            )
        )
        judges.append((jname, j_llm))

    api_sem = asyncio.Semaphore(args.api_concurrency)
    judge_sem = asyncio.Semaphore(args.judge_concurrency)
    conv_sem = asyncio.Semaphore(args.conv_concurrency)
    drop_lock = asyncio.Lock()

    print(
        f"=== Full 10-Conv Agentic LoCoMo Benchmark (Unlimited Tokens, Full Reasoning, No Budget Cap) ===\n"
        f"  Convs={len(data)} | Model={args.model} | Planner/Critic={args.aux_model} | Embed={args.embedding_model}\n"
        f"  Judges={args.judges}\n"
        f"  Agentic: max_steps={args.max_steps}, max_subqueries={args.max_subqueries}, top_k={args.top_k}, gleaning={args.gleaning_passes}\n"
        f"  Concurrency: convs={args.conv_concurrency}, api={args.api_concurrency}, judges={args.judge_concurrency}",
        flush=True,
    )

    t0 = time.perf_counter()
    tasks = [
        asyncio.create_task(
            evaluate_conversation(
                i,
                conv_obj,
                args=args,
                api_key=api_key,
                judges=judges,
                api_sem=api_sem,
                judge_sem=judge_sem,
                conv_sem=conv_sem,
                drop_lock=drop_lock,
                ledger=ledger,
            )
        )
        for i, conv_obj in enumerate(data)
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    completed: List[Dict[str, Any]] = []
    for i, r in enumerate(results):
        if isinstance(r, Exception):
            print(f"[Conv {i}] FAILED with {type(r).__name__}: {r}", flush=True)
        else:
            completed.append(r)

    total_wall_s = time.perf_counter() - t0
    report = aggregate_and_write_reports(completed, args, ledger, total_wall_s)
    o5 = report["overall_all5"]
    o4 = report["overall_cat1_to_4_mem0_slice"]
    print(
        f"\n=== FINAL FULL AGENTIC LoCoMo SUMMARY ===\n"
        f"  All 5 Cats ({o5['n']} QAs): {o5['correct']}/{o5['n']} ({o5['accuracy']*100:.2f}%)\n"
        f"  Cat 1-4 ({o4['n']} QAs)   : {o4['correct']}/{o4['n']} ({o4['accuracy']*100:.2f}%)\n"
        f"  Exact Total Spend: ${report['cost_and_usage']['total_usd']:.4f} in {total_wall_s:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
