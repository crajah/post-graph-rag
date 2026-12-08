"""Full 10-Conversation Paired LoCoMo 5-Category Benchmark (1,986 QAs x 2 Arms + 3 Judges).

Runs `post-graph-rag` across all 10 official Snap Research LoCoMo conversations
(272 sessions, 1,986 QA pairs spanning Multi-Hop, Temporal, Open-Domain,
Single-Hop, and Adversarial) via an OpenAI-compatible LiteLLM / OpenRouter proxy
against PostgreSQL 18. All database operations go strictly through post-graph-rag
and post-graph APIs (zero raw SQL).

Features:
- Paired design: each conversation is indexed once into its own disposable
  `schema_per_realm=True` realm and queried identically across Baseline
  (`enable_signals=False`) and Signals (`auto_reinforce_salience=True` +
  context tags) with shared query keywords.
- Independent 3-model majority judge panel (excluding the answering model from
  grading its own answers), reporting per-judge agreement rates.
- Reports BOTH the full 5-category score (1,986 QAs) AND the Cat 1-4
  non-adversarial slice (1,540 QAs, matching published Mem0 LoCoMo tables).
- Live penny-accurate USD budget guard via `on_usage` (`header_cost_usd` /
  `usage.cost`) with per-conversation JSON checkpoints for resume safety.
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
CKPT_DIR = REPORTS_DIR / "locomo_full_checkpoints"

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

# Fallback per-token USD rates if proxy omits x-litellm-response-cost header
FALLBACK_RATES: Dict[str, Tuple[float, float]] = {
    "google/gemini-3.6-flash": (0.75e-6, 3.75e-6),
    "openai/gpt-oss-120b": (0.03e-6, 0.19e-6),
    "deepseek/deepseek-v4.1-flash-1017": (0.036e-6, 0.50e-6),
    "qwen/qwen3.8-flash": (0.11e-6, 0.38e-6),
    "google/gemini-embedding-001": (0.15e-6, 0.0),
    "openai/text-embedding-3-small": (0.02e-6, 0.0),
}

CAT_NAMES = {
    1: "Multi-Hop",
    2: "Temporal",
    3: "Open-Domain",
    4: "Single-Hop",
    5: "Adversarial",
}

LOCOMO_EXTRACTION_PROMPT = """You are extracting a temporal knowledge graph from a multi-session conversation between two friends.

Extract ENTITIES (always preserving exact speaker names plus places, events, organizations, hobbies, jobs, pets, relationships, and dates) and TRIPLES capturing concrete facts, actions, plans, preferences, and dates attributed to the CORRECT speaker.

RULES:
1. NEVER mix up who did what. Every action, hobby, event, or plan must attach to the exact speaker who stated it.
2. DATES ARE MANDATORY. Every conversation begins with '[Conversation on <date>]'. Put the resolved ISO date (YYYY-MM-DD) in `valid_from` on every triple. NEVER copy the conversation date onto an event that happened earlier: resolve relative time phrases explicitly (for example, 'yesterday' -> 1 day before the conversation date; 'last week' -> ~7 days before and note 'the week before <date>' in description; 'last year' -> prior calendar year).
3. Keep predicates crisp and readable: 'attended', 'painted', 'researched', 'ran', 'plans_to', 'is_identity', 'has_children', 'visited', 'likes', 'moved_from', 'works_as', 'signed_up_for'.

Return strictly the required JSON structure."""

LOCOMO_JUDGE_PROMPT = """You are grading an answer against the official LoCoMo reference answer.

Mark CORRECT if the candidate answer conveys the same core factual information as the reference answer (minor wording differences, concise phrasing, or extra accurate context are fine). Mark INCORRECT if it contradicts the reference, attributes the fact to the wrong speaker, omits the core answer, or refuses when the reference has an answer.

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

ANSWER_HINT = (
    "\n\nAnswer concisely and directly based on the retrieved conversations. "
    "Pay strict attention to which speaker did each action and resolve relative dates against session dates. "
    "For hypothetical, likelihood, or character-inference questions (such as 'Would X...' or 'What traits...'), "
    "make a direct, grounded inference from the speaker's stated experiences and feelings (e.g., 'Likely yes' or 'Likely no' with the brief reason) rather than refusing. "
    "Only say an action is unsupported or misattributed when the question swaps speakers or asks about a concrete factual event that never happened to that person."
)


class BudgetExceededError(RuntimeError):
    """Raised when live spend reaches the configured USD budget ceiling."""


class CostTracker:
    """Thread/async-safe real-time USD and token accumulator."""

    def __init__(self, budget_usd: float) -> None:
        self.budget_usd = float(budget_usd)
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

    def check_budget(self) -> None:
        if self.total_usd >= self.budget_usd:
            raise BudgetExceededError(
                f"Live spend ${self.total_usd:.4f} reached hard budget ceiling ${self.budget_usd:.2f}"
            )

    def snapshot(self) -> Dict[str, Any]:
        return {
            "total_usd": round(self.total_usd, 6),
            "budget_usd": self.budget_usd,
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "by_model_usd": {k: round(v, 6) for k, v in sorted(self.by_model_usd.items())},
            "by_op_usd": {k: round(v, 6) for k, v in sorted(self.by_op_usd.items())},
        }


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


def render_locomo_session(turns: List[Dict[str, Any]], date_time: str) -> str:
    lines = [f"[Conversation on {date_time}]"]
    for t in turns:
        spk = t.get("speaker", "Speaker")
        txt = (t.get("text") or "").strip()
        if txt:
            lines.append(f"{spk}: {txt}")
    return "\n".join(lines)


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
    api_sem: asyncio.Semaphore,
    tracker: CostTracker,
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
            async with api_sem:
                tracker.check_budget()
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
    if not votes:
        ok = False
    else:
        ok = sum(1 for v in votes.values() if v) > (len(votes) / 2.0)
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
    tracker: CostTracker,
) -> Dict[str, Any]:
    ckpt_path = CKPT_DIR / f"conv_{conv_idx:02d}.json"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    cached: Dict[str, Any] = {}
    if args.resume and ckpt_path.exists():
        cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if cached.get("completed") is True:
            print(
                f"[Conv {conv_idx}] Resumed from checkpoint: "
                f"base={cached['summary']['baseline_correct']}/{cached['summary']['total_questions']} "
                f"sig={cached['summary']['signals_correct']}/{cached['summary']['total_questions']}",
                flush=True,
            )
            return cached

    def save_ckpt(payload: Dict[str, Any]) -> None:
        ckpt_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    async with conv_sem:
        tracker.check_budget()
        run_tag = args.reuse_tag or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        realm = f"locomo_full_c{conv_idx}_{run_tag}"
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
            pool_max_size=10,
            gleaning_passes=0,
            max_concurrent_chunks=args.chunk_concurrency,
            chunk_chars=3600,
            embed_relations=True,
            merge_strategy="rrf",
            extraction_prompt=LOCOMO_EXTRACTION_PROMPT,
            enable_signals=True,
            signal_scope="space",
            max_retries=15,
            retry_deadline_secs=600,
            on_usage=tracker.record_event,
        )
        rag = GraphRAG(cfg)
        if args.reasoning_effort:
            orig_call_raw = rag.llm._call_raw

            async def _call_raw_with_effort(resource, method_name, **kwargs):
                if method_name in ("create", "parse") and "messages" in kwargs:
                    kwargs.setdefault("extra_body", {"reasoning_effort": args.reasoning_effort})
                return await orig_call_raw(resource, method_name, **kwargs)

            rag.llm._call_raw = _call_raw_with_effort  # type: ignore[method-assign]
        await rag.initialize()

        try:
            t_idx = time.perf_counter()
            existing_ents = await rag.store.client.get_vertices("entities", realm, space=space)
            if args.reuse_tag and existing_ents:
                ents = existing_ents
                rels = await rag.store.client.get_edges("relations", realm, space=space)
                idx_s = 0.0
                # Clear any leftover salience signals from a prior interrupted run so Arm 2 starts pristine
                leftover = await rag.get_top_entities_by_signal("salience", limit=1000, space=space)
                for ent_v, _ in leftover:
                    await rag.clear_entity_signal(ent_v.id, "salience", propagate=False, space=space)
                print(
                    f"[Conv {conv_idx}] Reusing existing realm '{realm}' -> "
                    f"{len(ents)} entities, {len(rels)} relations "
                    f"(cleared {len(leftover)} prior salience rows, $0.00 re-index)",
                    flush=True,
                )
            else:
                print(
                    f"[Conv {conv_idx}] Indexing {len(sess_keys)} sessions ({len(questions)} QAs)...",
                    flush=True,
                )
                for sk in sess_keys:
                    tracker.check_budget()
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
                    f"(live spend=${tracker.total_usd:.2f})",
                    flush=True,
                )

            # Extract query keywords ONCE per question using cheap auxiliary model
            async def extract_kw(q_text: str) -> Tuple[List[str], List[str]]:
                async with api_sem:
                    tracker.check_budget()
                    kw = await rag.extractor.extract_keywords(q_text)
                    return (
                        list(kw.high_level_keywords or []),
                        list(kw.low_level_keywords or []),
                    )

            fixed_kws = await asyncio.gather(*(extract_kw(q["question"]) for q in questions))

            # Arm 1: Baseline (enable_signals=False) - micro-batched & resumable every 16 QAs
            base_rows: List[Dict[str, Any]] = []
            if args.resume and cached.get("baseline_details"):
                base_rows = list(cached["baseline_details"])
            base_s = float(cached.get("timings_sec", {}).get("baseline", 0.0))

            if len(base_rows) == len(questions):
                base_ok = sum(r["correct"] for r in base_rows)
                print(
                    f"[Conv {conv_idx}] Resumed Baseline from checkpoint: {base_ok}/{len(base_rows)} "
                    f"({100.0 * base_ok / max(1, len(base_rows)):.1f}%)",
                    flush=True,
                )
            else:
                rag.config.enable_signals = False
                rag.config.use_signals_in_retrieval = False
                rag.config.auto_reinforce_salience = False
                t_b = time.perf_counter()

                async def run_base_q(idx: int, q: Dict[str, Any], kw: Tuple[List[str], List[str]]) -> Dict[str, Any]:
                    hl, ll = kw
                    async with api_sem:
                        tracker.check_budget()
                        out = await rag.query(
                            q["question"] + ANSWER_HINT,
                            QueryParam(
                                mode="mix",
                                top_k=args.top_k,
                                max_total_tokens=args.max_total_tokens or None,
                                max_entity_tokens=args.max_entity_tokens or None,
                                max_relation_tokens=args.max_relation_tokens or None,
                                space=space,
                                hl_keywords=hl,
                                ll_keywords=ll,
                            ),
                        )
                    ans = str(out.get("answer", "")).strip()
                    ok, votes, f1 = await judge_answer_panel(judges, q, ans, judge_sem, tracker)
                    return {
                        "idx": idx,
                        "category": int(q["category"]),
                        "category_name": CAT_NAMES[int(q["category"])],
                        "question": q["question"],
                        "gold": str(q.get("answer", q.get("adversarial_answer", ""))),
                        "correct": ok,
                        "votes": votes,
                        "f1": f1,
                        "answer": ans[:800],
                    }

                base_batch = 16
                for start in range(len(base_rows), len(questions), base_batch):
                    batch_coros = [
                        run_base_q(i, questions[i], fixed_kws[i])
                        for i in range(start, min(start + base_batch, len(questions)))
                    ]
                    base_rows.extend(await asyncio.gather(*batch_coros))
                    save_ckpt({
                        "conv_idx": conv_idx,
                        "completed": False,
                        "baseline_completed": len(base_rows) == len(questions),
                        "realm": realm,
                        "sessions": len(sess_keys),
                        "entities": len(ents),
                        "relations": len(rels),
                        "timings_sec": {"index": round(idx_s, 1), "baseline": round(base_s + (time.perf_counter() - t_b), 1)},
                        "summary": {
                            "total_questions": len(questions),
                            "baseline_completed": len(base_rows),
                            "baseline_correct": sum(r["correct"] for r in base_rows),
                        },
                        "baseline_details": base_rows,
                        "signals_details": list(cached.get("signals_details", [])),
                    })
                base_s += time.perf_counter() - t_b
                base_ok = sum(r["correct"] for r in base_rows)
                print(
                    f"[Conv {conv_idx}] Baseline done: {base_ok}/{len(base_rows)} "
                    f"({100.0 * base_ok / max(1, len(base_rows)):.1f}%) in {base_s:.1f}s "
                    f"(live spend=${tracker.total_usd:.2f})",
                    flush=True,
                )

            # Arm 2: Signals enabled with auto-reinforcing salience + context tags
            rag.config.enable_signals = True
            rag.config.use_signals_in_retrieval = True
            rag.config.retrieval_signal_channel = "salience"
            rag.config.retrieval_signal_weight = 0.25
            rag.config.auto_reinforce_salience = True
            rag.config.auto_reinforce_salience_delta = 0.15
            t_s = time.perf_counter()

            async def run_sig_q(idx: int, q: Dict[str, Any], kw: Tuple[List[str], List[str]]) -> Dict[str, Any]:
                hl, ll = kw
                async with api_sem:
                    tracker.check_budget()
                    out = await rag.query(
                        q["question"] + ANSWER_HINT,
                        QueryParam(
                            mode="mix",
                            top_k=args.top_k,
                            max_total_tokens=args.max_total_tokens or None,
                            max_entity_tokens=args.max_entity_tokens or None,
                            max_relation_tokens=args.max_relation_tokens or None,
                            space=space,
                            hl_keywords=hl,
                            ll_keywords=ll,
                            signal_channel="salience",
                            signal_weight=0.25,
                            include_signals_in_context=True,
                        ),
                    )
                ans = str(out.get("answer", "")).strip()
                ok, votes, f1 = await judge_answer_panel(judges, q, ans, judge_sem, tracker)
                return {
                    "idx": idx,
                    "category": int(q["category"]),
                    "category_name": CAT_NAMES[int(q["category"])],
                    "question": q["question"],
                    "gold": str(q.get("answer", q.get("adversarial_answer", ""))),
                    "correct": ok,
                    "votes": votes,
                    "f1": f1,
                    "answer": ans[:800],
                }

            # Run in micro-batches of 8 so salience accumulates across waves while checkpointing progress
            sig_rows: List[Dict[str, Any]] = list(cached.get("signals_details", [])) if args.resume else []
            batch_sz = 8
            for start in range(len(sig_rows), len(questions), batch_sz):
                batch_coros = [
                    run_sig_q(i, questions[i], fixed_kws[i])
                    for i in range(start, min(start + batch_sz, len(questions)))
                ]
                sig_rows.extend(await asyncio.gather(*batch_coros))
                save_ckpt({
                    "conv_idx": conv_idx,
                    "completed": False,
                    "baseline_completed": True,
                    "realm": realm,
                    "sessions": len(sess_keys),
                    "entities": len(ents),
                    "relations": len(rels),
                    "timings_sec": {"index": round(idx_s, 1), "baseline": round(base_s, 1)},
                    "summary": {
                        "total_questions": len(base_rows),
                        "baseline_correct": base_ok,
                        "signals_completed": len(sig_rows),
                        "signals_correct": sum(r["correct"] for r in sig_rows),
                    },
                    "baseline_details": base_rows,
                    "signals_details": sig_rows,
                })
            sig_s = time.perf_counter() - t_s
            sig_ok = sum(r["correct"] for r in sig_rows)

            top_sal = await rag.get_top_entities_by_signal("salience", limit=6, space=space)
            top_sal_list = [
                {"entity": v.payload.get("name"), "salience": round(val, 4)} for v, val in top_sal
            ]

            better = sum(1 for b, s in zip(base_rows, sig_rows) if s["correct"] and not b["correct"])
            worse = sum(1 for b, s in zip(base_rows, sig_rows) if b["correct"] and not s["correct"])

            conv_result = {
                "conv_idx": conv_idx,
                "completed": True,
                "sessions": len(sess_keys),
                "entities": len(ents),
                "relations": len(rels),
                "timings_sec": {
                    "index": round(idx_s, 1),
                    "baseline": round(base_s, 1),
                    "signals": round(sig_s, 1),
                },
                "summary": {
                    "total_questions": len(base_rows),
                    "baseline_correct": base_ok,
                    "signals_correct": sig_ok,
                    "better": better,
                    "worse": worse,
                    "unchanged": len(base_rows) - better - worse,
                },
                "top_auto_salience_entities": top_sal_list,
                "baseline_details": base_rows,
                "signals_details": sig_rows,
            }
            save_ckpt(conv_result)
            print(
                f"[Conv {conv_idx}] Signals done : {sig_ok}/{len(sig_rows)} "
                f"({100.0 * sig_ok / max(1, len(sig_rows)):.1f}%, +{better}/-{worse}) in {sig_s:.1f}s "
                f"(live spend=${tracker.total_usd:.2f})",
                flush=True,
            )
            # Drop realm ONLY after full conversation checkpoint is safely persisted
            if not args.keep_realms:
                async with drop_lock:
                    await rag.store.client.drop_realm(realm, cascade=True)
            return conv_result
        finally:
            await rag.close()


def aggregate_and_write_reports(
    conv_results: List[Dict[str, Any]],
    args: argparse.Namespace,
    tracker: CostTracker,
    total_wall_s: float,
    budget_hit: bool,
) -> Dict[str, Any]:
    all_base = [r for cr in conv_results for r in cr["baseline_details"]]
    all_sig = [r for cr in conv_results for r in cr["signals_details"]]

    def slice_stats(base_list: List[Dict[str, Any]], sig_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(base_list)
        b_ok = sum(r["correct"] for r in base_list)
        s_ok = sum(r["correct"] for r in sig_list)
        better = sum(1 for b, s in zip(base_list, sig_list) if s["correct"] and not b["correct"])
        worse = sum(1 for b, s in zip(base_list, sig_list) if b["correct"] and not s["correct"])
        return {
            "n": n,
            "baseline_correct": b_ok,
            "baseline_acc": round(b_ok / max(1, n), 4),
            "signals_correct": s_ok,
            "signals_acc": round(s_ok / max(1, n), 4),
            "delta": round((s_ok - b_ok) / max(1, n), 4),
            "better": better,
            "worse": worse,
            "unchanged": n - better - worse,
            "baseline_f1": round(sum(r["f1"] for r in base_list) / max(1, n), 4),
            "signals_f1": round(sum(r["f1"] for r in sig_list) / max(1, n), 4),
        }

    overall_all5 = slice_stats(all_base, all_sig)
    cat14_base = [r for r in all_base if r["category"] in (1, 2, 3, 4)]
    cat14_sig = [r for r in all_sig if r["category"] in (1, 2, 3, 4)]
    overall_cat14 = slice_stats(cat14_base, cat14_sig)

    by_category: Dict[str, Dict[str, Any]] = {}
    for cat in (1, 2, 3, 4, 5):
        b_c = [r for r in all_base if r["category"] == cat]
        s_c = [r for r in all_sig if r["category"] == cat]
        by_category[CAT_NAMES[cat]] = slice_stats(b_c, s_c)

    # Judge agreement against majority verdict
    judge_agreement: Dict[str, Dict[str, Any]] = {}
    combined_rows = all_base + all_sig
    for jname in args.judges:
        cast = [(r["correct"], r["votes"][jname]) for r in combined_rows if jname in r.get("votes", {})]
        agree = sum(1 for maj, v in cast if maj == v)
        judge_agreement[jname] = {
            "votes_cast": len(cast),
            "agree_with_panel": agree,
            "agreement_rate": round(agree / max(1, len(cast)), 4),
        }

    pg_ver = importlib.metadata.version("post-graph")
    pgr_ver = PGR_VERSION

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": "LoCoMo Full Paired 5-Category Benchmark (Snap Research locomo10.json)",
        "stack": {"post_graph": pg_ver, "post_graph_rag": pgr_ver},
        "models": {
            "answering_and_extraction": args.model,
            "auxiliary_keywords": args.aux_model,
            "embedding": args.embedding_model,
            "embedding_dim": args.embedding_dim,
            "judge_panel": args.judges,
        },
        "conversations_completed": len(conv_results),
        "total_sessions": sum(cr["sessions"] for cr in conv_results),
        "total_entities": sum(cr["entities"] for cr in conv_results),
        "total_relations": sum(cr["relations"] for cr in conv_results),
        "wall_seconds": round(total_wall_s, 1),
        "budget_ceiling_hit": budget_hit,
        "cost_and_usage": tracker.snapshot(),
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
        "# Full Paired LoCoMo 5-Category Benchmark Report (OpenRouter `google/gemini-3.6-flash`)",
        "",
        f"* **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"* **Stack:** `post-graph=={pg_ver}`, `post-graph-rag=={pgr_ver}`, PostgreSQL 18 (`schema_per_realm=True`)",
        f"* **Models (OpenRouter via LiteLLM):** extraction & synthesis `{args.model}`, auxiliary keywords `{args.aux_model}`, embeddings `{args.embedding_model}` ({args.embedding_dim}-d)",
        f"* **Independent 3-Judge Panel:** `{', '.join(args.judges)}` (answering model excluded from jury)",
        f"* **Scope Completed:** {report['conversations_completed']}/10 conversations, {report['total_sessions']} sessions, {o5['n']} QAs x 2 arms ({2 * o5['n']} answers, {report['total_entities']} entities, {report['total_relations']} relations)",
        f"* **Wall Time & Exact Spend:** `{report['wall_seconds']}s`, **`${cost['total_usd']:.4f}` USD** (budget ceiling `${cost['budget_usd']:.2f}`, hit=`{budget_hit}`)",
        "",
        "## Headline Paired Accuracy",
        "",
        "| Benchmark Slice | N | Baseline (`enable_signals=False`) | Signals (`auto_reinforce_salience=True`) | Delta | Better / Worse / Unchanged |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
        f"| **All 5 Categories (Official Full LoCoMo)** | **{o5['n']}** | **{o5['baseline_correct']}/{o5['n']} ({o5['baseline_acc']*100:.1f}%)** | **{o5['signals_correct']}/{o5['n']} ({o5['signals_acc']*100:.1f}%)** | **{o5['delta']*100:+.1f} pts** | **+{o5['better']} / -{o5['worse']} / ={o5['unchanged']}** |",
        f"| **Cat 1-4 Non-Adversarial (Mem0 protocol slice)** | **{o4['n']}** | **{o4['baseline_correct']}/{o4['n']} ({o4['baseline_acc']*100:.1f}%)** | **{o4['signals_correct']}/{o4['n']} ({o4['signals_acc']*100:.1f}%)** | **{o4['delta']*100:+.1f} pts** | **+{o4['better']} / -{o4['worse']} / ={o4['unchanged']}** |",
        "",
        "## Breakdown by Official LoCoMo Category",
        "",
        "| Category | N | Baseline | Signals (`salience`) | Delta | Better / Worse |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for cname, cs in by_category.items():
        lines.append(
            f"| {cname} | {cs['n']} | {cs['baseline_correct']}/{cs['n']} ({cs['baseline_acc']*100:.1f}%) "
            f"| {cs['signals_correct']}/{cs['n']} ({cs['signals_acc']*100:.1f}%) "
            f"| {cs['delta']*100:+.1f} pts | +{cs['better']} / -{cs['worse']} |"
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
        "| Conv | Sessions | Entities | Relations | Baseline | Signals | Better / Worse |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for pc in report["per_conversation"]:
        n = pc["total_questions"]
        lines.append(
            f"| {pc['conv_idx']} | {pc['sessions']} | {pc['entities']} | {pc['relations']} "
            f"| {pc['baseline_correct']}/{n} ({100*pc['baseline_correct']/max(1,n):.1f}%) "
            f"| {pc['signals_correct']}/{n} ({100*pc['signals_correct']/max(1,n):.1f}%) "
            f"| +{pc['better']} / -{pc['worse']} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote reports:\n  {json_path}\n  {md_path}", flush=True)
    return report


async def main() -> None:
    parser = argparse.ArgumentParser(description="Full paired 10-conv LoCoMo benchmark via LiteLLM/OpenRouter.")
    parser.add_argument("--api-base", default=os.environ.get("OPENAI_API_BASE", DEFAULT_API_BASE))
    parser.add_argument("--db-uri", default=os.environ.get("POSTGRES_URI", DEFAULT_DB_URI))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--aux-model", default=DEFAULT_AUX_MODEL)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--embedding-dim", type=int, default=DEFAULT_EMBED_DIM)
    parser.add_argument("--judges", nargs="+", default=DEFAULT_JUDGES)
    parser.add_argument("--conv-concurrency", type=int, default=2)
    parser.add_argument("--api-concurrency", type=int, default=24)
    parser.add_argument("--judge-concurrency", type=int, default=32)
    parser.add_argument("--chunk-concurrency", type=int, default=6)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--max-total-tokens", type=int, default=12000)
    parser.add_argument("--max-entity-tokens", type=int, default=1500)
    parser.add_argument("--max-relation-tokens", type=int, default=2000)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--budget-usd", type=float, default=24.50)
    parser.add_argument("--max-convs", type=int, default=10)
    parser.add_argument("--max-qa-per-conv", type=int, default=0)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--keep-realms", action="store_true", default=False)
    parser.add_argument("--reuse-tag", default="")
    parser.add_argument("--out-json", default="locomo_full_paired_gemini36_openrouter.json")
    parser.add_argument("--out-md", default="locomo_full_paired_gemini36_openrouter.md")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LITELLM_API_KEY") or ""
    if not api_key:
        raise SystemExit("OPENAI_API_KEY (or LITELLM_API_KEY) must be set in environment.")

    data = json.loads(DATA_FILE.read_text(encoding="utf-8"))[: args.max_convs]
    tracker = CostTracker(budget_usd=args.budget_usd)

    judges: List[Tuple[str, LLMService]] = []
    for jname in args.judges:
        j_llm = LLMService(
            RAGConfig(
                api_base=args.api_base,
                api_key=api_key,
                model=jname,
                embedding_model=args.embedding_model,
                embedding_dim=args.embedding_dim,
                max_retries=10,
                retry_deadline_secs=300,
                on_usage=tracker.record_event,
            )
        )
        judges.append((jname, j_llm))

    api_sem = asyncio.Semaphore(args.api_concurrency)
    judge_sem = asyncio.Semaphore(args.judge_concurrency)
    conv_sem = asyncio.Semaphore(args.conv_concurrency)
    drop_lock = asyncio.Lock()

    print(
        f"=== Full Paired LoCoMo Benchmark ===\n"
        f"  Convs={len(data)} | Model={args.model} | Aux={args.aux_model} | Embed={args.embedding_model}\n"
        f"  Judges={args.judges}\n"
        f"  Concurrency: convs={args.conv_concurrency}, api={args.api_concurrency}, chunks={args.chunk_concurrency}\n"
        f"  Context: top_k={args.top_k}, max_total_tokens={args.max_total_tokens} | Budget ceiling=${args.budget_usd:.2f}",
        flush=True,
    )

    t0 = time.perf_counter()
    budget_hit = False
    completed: List[Dict[str, Any]] = []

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
                tracker=tracker,
            )
        )
        for i, conv_obj in enumerate(data)
    ]

    results = await asyncio.gather(*tasks, return_exceptions=True)
    for i, r in enumerate(results):
        if isinstance(r, BudgetExceededError):
            budget_hit = True
            print(f"[Conv {i}] Stopped cleanly at budget ceiling: {r}", flush=True)
        elif isinstance(r, Exception):
            print(f"[Conv {i}] FAILED with {type(r).__name__}: {r}", flush=True)
        else:
            completed.append(r)

    total_wall_s = time.perf_counter() - t0
    report = aggregate_and_write_reports(completed, args, tracker, total_wall_s, budget_hit)
    o5 = report["overall_all5"]
    o4 = report["overall_cat1_to_4_mem0_slice"]
    print(
        f"\n=== FINAL FULL LoCoMo SUMMARY ===\n"
        f"  All 5 Cats ({o5['n']} QAs): Base={o5['baseline_acc']*100:.1f}% | Sig={o5['signals_acc']*100:.1f}% ({o5['delta']*100:+.1f} pts, +{o5['better']}/-{o5['worse']})\n"
        f"  Cat 1-4 ({o4['n']} QAs)   : Base={o4['baseline_acc']*100:.1f}% | Sig={o4['signals_acc']*100:.1f}% ({o4['delta']*100:+.1f} pts, +{o4['better']}/-{o4['worse']})\n"
        f"  Exact Total Spend: ${report['cost_and_usage']['total_usd']:.4f} / ${args.budget_usd:.2f} in {total_wall_s:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
