"""Paper #2 Multi-Year SEC Boeing 10-K Source-Contamination, Hub-Bleed Protection,
Retraction Recovery & Zero-DELETE Tombstone Frontier Evaluation.

Runs a reproducible 4-arm paired evaluation on PostgreSQL 18 (pgvector,
`schema_per_realm=True`) across ALL 5 real Boeing SEC Form 10-K filings
(`FY2006`, `FY2012`, `FY2018`, `FY2020`, `FY2024`) in `evaluation/sec_boeing/`
using OpenRouter via LiteLLM proxy (`http://127.0.0.1:4000/v1`):

  - Extraction & synthesis: `google/gemini-3.6-flash` (unlimited tokens, full reasoning)
  - Auxiliary query keywords: `openai/gpt-oss-120b`
  - Embeddings: `google/gemini-embedding-001` (1536-d)
  - Independent 3-judge majority panel (Gemini excluded):
      `openai/gpt-oss-120b`, `deepseek/deepseek-v4.1-flash-1017`, `qwen/qwen3.8-flash`

All database operations go strictly through `post-graph-rag` and `post-graph` APIs
(zero raw SQL, zero direct Postgres driver calls; disposable realm dropped via
`rag.store.client.drop_realm(realm, cascade=True)` in `finally`).

Evaluated paired arms on the IDENTICAL indexed graph with IDENTICAL query keywords
(`top_k=8`, `mode="mix"`, unlimited context tokens):
  Arm 1 (`contaminated_baseline`):
      `enable_signals=False`, all 5 filings active.
  Arm 2 (`retracted_naive_hub_bleed`):
      `emit_source_signal(..., "source_trust", -1.0, propagate=True, exclude_shared_hubs=False)`
      on the 4 stale filings (`FY2006..FY2020`) and `+1.0` on `FY2024`, queried with
      `min_signal=-0.2`. Measures shared cross-era hub poisoning (`< -0.2`) and drop rate.
  Arm 3 (`retracted_hub_safe`):
      Clears Arm 2 signals via `clear_source_signal(..., propagate=True, exclude_shared_hubs=False)`
      and verifies exact `0.000000` max document & entity residual. Then emits with
      `exclude_shared_hubs=True` (`-1.0` on 4 stale filings, `+1.0` on `FY2024`),
      queried with `min_signal=-0.2` and `include_signals_in_context=True`.
      Verifies shared-hub protection, non-destructive audit preservation (`100%` rows),
      and exact `0.000000` residual after `clear_source_signal(..., exclude_shared_hubs=True)`.
  Arm 4 (`tombstoned_zero_delete`):
      Calls `v1.27.0` `rag.tombstone_document(doc_key, space=..., reason="superseded_annual_filing")`
      on the 4 stale filings (UPDATE-only, zero SQL DELETE), verifies idempotency,
      `100%` non-destructive document row preservation (`tombstoned=True`), `0.0%`
      stale chunk leak, `1.0000` `source_doc_keys` provenance accuracy (`FY2024` only),
      and answer accuracy with `include_provenance=True`.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from post_graph import SignalSpec

from post_graph_rag import DocumentMetadata, GraphRAG, QueryParam, RAGConfig
from post_graph_rag import __version__ as PGR_VERSION
from post_graph_rag.chunking import paragraph_chunker
from post_graph_rag.llm import LLMService
from post_graph_rag.signals import build_rag_ripple_policy

REPO_ROOT = Path(__file__).resolve().parent.parent
BOEING_DIR = REPO_ROOT / "evaluation" / "sec_boeing"
REPORTS_DIR = REPO_ROOT / "reports"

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
SPACE = "boeing_sec_multiyear"
SIGNAL_CHANNEL = "source_trust"
MIN_SIGNAL = -0.2
SIGNAL_WEIGHT = 0.75
TOMBSTONE_REASON = "superseded_annual_filing"

# Fallback per-token USD rates if proxy omits cost headers.
FALLBACK_RATES: Dict[str, Tuple[float, float]] = {
    "google/gemini-3.6-flash": (0.75e-6, 3.75e-6),
    "openai/gpt-oss-120b": (0.03e-6, 0.19e-6),
    "deepseek/deepseek-v4.1-flash-1017": (0.036e-6, 0.50e-6),
    "qwen/qwen3.8-flash": (0.11e-6, 0.38e-6),
    "google/gemini-embedding-001": (0.15e-6, 0.0),
}


@dataclass(frozen=True)
class FilingSpec:
    filename: str
    doc_key: str
    era: str
    stale: bool
    max_chars: int


# Contiguous Item 7 MD&A prefixes covering Overview + Consolidated Results +
# Segment Results (BCA, BDS/IDS, BGS/BCC) + Liquidity/Pension/Acquisitions
# verbatim from disk for all 5 real Boeing SEC Form 10-K filings.
FILINGS: Tuple[FilingSpec, ...] = (
    FilingSpec("01_Boeing_10K_FY2006.txt", "sec:boeing:10k:fy2006", "fy2006", True, 28500),
    FilingSpec("02_Boeing_10K_FY2012.txt", "sec:boeing:10k:fy2012", "fy2012", True, 26000),
    FilingSpec("03_Boeing_10K_FY2018.txt", "sec:boeing:10k:fy2018", "fy2018", True, 26500),
    FilingSpec("04_Boeing_10K_FY2020.txt", "sec:boeing:10k:fy2020", "fy2020", True, 31000),
    FilingSpec("05_Boeing_10K_FY2024.txt", "sec:boeing:10k:fy2024", "fy2024", False, 27500),
)

STALE_DOC_KEYS: Set[str] = {f.doc_key for f in FILINGS if f.stale}
STALE_FILENAMES: Set[str] = {f.filename for f in FILINGS if f.stale}
CURRENT_SPEC: FilingSpec = next(f for f in FILINGS if not f.stale)
CURRENT_DOC_KEY: str = CURRENT_SPEC.doc_key
CURRENT_FILENAME: str = CURRENT_SPEC.filename


@dataclass(frozen=True)
class EvalQuestion:
    qid: str
    topic: str
    question: str
    gold: str
    required_verbatim_phrases: Tuple[str, ...]
    competing_stale_context: str


# 20 verifiable current-state FY2024 questions whose gold facts appear verbatim
# in the indexed excerpt of `05_Boeing_10K_FY2024.txt`, with no year leak in
# the prompt so baseline retrieval faces real multi-year contamination.
QUESTIONS: Tuple[EvalQuestion, ...] = (
    EvalQuestion(
        qid="q01_revenue_change",
        topic="Consolidated Revenues",
        question=(
            "Did Boeing's total consolidated revenues increase or decrease in its latest "
            "fiscal year compared with the prior year, and by how much (including the "
            "segment drivers at BCA, BDS, and BGS)?"
        ),
        gold=(
            "Revenues decreased by $11,277 million in 2024 compared with 2023, driven by "
            "lower revenues at BCA (down $11,040 million) and BDS (down $1,015 million), "
            "partially offset by higher revenues at BGS (up $827 million)."
        ),
        required_verbatim_phrases=(
            "Revenues decreased by $11,277 million in 2024 compared with 2023",
            "BCA revenues decreased by $11,040 million",
            "BDS revenues decreased by $1,015 million",
            "BGS revenues increased by $827 million",
        ),
        competing_stale_context="FY2006 +15%; FY2012 +$12,963M (+19%); FY2018 +$7,122M (+8%); FY2020 BCA -$16,093M.",
    ),
    EvalQuestion(
        qid="q02_net_loss_and_gaap_op_loss",
        topic="GAAP Net & Operating Loss",
        question=(
            "What were Boeing's latest annual GAAP net loss or earnings attributable to "
            "Boeing shareholders and GAAP loss or earnings from operations?"
        ),
        gold=(
            "In 2024, GAAP net loss attributable to Boeing shareholders was $11,817 million "
            "and GAAP loss from operations was $10,707 million."
        ),
        required_verbatim_phrases=(
            "Net loss attributable to Boeing shareholders ($11,817)",
            "Loss from operations (GAAP) ($10,707)",
        ),
        competing_stale_context="FY2020 net loss $11,873M and operating loss $12,767M; FY2018 net earnings $10,460M.",
    ),
    EvalQuestion(
        qid="q03_operating_margin_and_cos",
        topic="Consolidated Margin & Cost of Sales",
        question=(
            "What were Boeing's consolidated operating margin and cost of sales as a "
            "percentage of revenues in its most recent fiscal year?"
        ),
        gold=(
            "In 2024, Boeing's consolidated operating margin was -16.1% ((16.1)%) and "
            "cost of sales as a percentage of revenues was 103.0%."
        ),
        required_verbatim_phrases=(
            "Operating margins (16.1) %",
            "Cost of sales as a % of Revenues 103.0 %",
        ),
        competing_stale_context="FY2020 core operating margin -24.3% and cost of sales 109.8%.",
    ),
    EvalQuestion(
        qid="q04_core_loss_and_eps",
        topic="Non-GAAP Core Loss & EPS",
        question=(
            "What were Boeing's non-GAAP core operating loss or earnings and core loss "
            "or earnings per share in its latest fiscal year?"
        ),
        gold=(
            "In 2024, Boeing's non-GAAP core operating loss was $11,811 million and "
            "core loss per share was -$20.38 ($20.38 loss per share)."
        ),
        required_verbatim_phrases=(
            "Core operating loss ($11,811)",
            "Core loss per share ($20.38)",
        ),
        competing_stale_context="FY2020 core operating loss $14,150M; FY2018 core operating earnings $10,660M.",
    ),
    EvalQuestion(
        qid="q05_bca_operating_results",
        topic="BCA Segment Results",
        question=(
            "What were Commercial Airplanes (BCA) operating loss or earnings, operating "
            "margin, and total reach-forward losses on the 777X and 767 programs in the "
            "latest fiscal year?"
        ),
        gold=(
            "In 2024, BCA had an operating loss of $7,969 million, an operating margin of "
            "-34.9% ((34.9)%), and recorded reach-forward losses of $4,079 million on the "
            "777X and 767 programs (along with $443 million of 737-9 customer considerations)."
        ),
        required_verbatim_phrases=(
            "BCA loss from operations was $7,969 million in 2024",
            "Operating margins (34.9) %",
            "reach-forward losses of $4,079 million on the 777X and 767 programs",
            "$443 million of 737-9 customer considerations",
        ),
        competing_stale_context="FY2020 BCA loss $13,847M and $6,493M 777X reach-forward loss; FY2018 BCA +$7,830M.",
    ),
    EvalQuestion(
        qid="q06_bds_segment_results",
        topic="BDS Segment Results",
        question=(
            "What were Defense, Space & Security (BDS) revenues, operating loss or "
            "earnings, and operating margin in the most recent fiscal year?"
        ),
        gold=(
            "In 2024, BDS revenues were $23,918 million (down $1,015 million from 2023), "
            "BDS loss from operations was $5,413 million, and BDS operating margin was "
            "-22.6% ((22.6)%)."
        ),
        required_verbatim_phrases=(
            "Defense, Space & Security 23,918",
            "BDS loss from operations in 2024 was $5,413 million",
            "Operating margins (22.6) %",
        ),
        competing_stale_context="FY2020 BDS operating margin 5.9%; FY2018 BDS revenues +$2,634M; FY2012 BDS +$631M.",
    ),
    EvalQuestion(
        qid="q07_bds_fixed_price_losses",
        topic="BDS Fixed-Price Development Losses",
        question=(
            "In the latest fiscal year, how much in total losses did BDS incur across its "
            "five major fixed-price development programs, and what were the individual "
            "losses on KC-46A Tanker and T-7A Red Hawk?"
        ),
        gold=(
            "In 2024, losses on BDS's five major fixed-price development programs totaled "
            "$5,013 million, including $2,002 million on KC-46A Tanker and $1,770 million "
            "on T-7A Red Hawk (plus Commercial Crew $523 million, VC-25B $379 million, "
            "and MQ-25 $339 million)."
        ),
        required_verbatim_phrases=(
            "losses incurred on the five major fixed-price development programs totaled $5,013 million",
            "KC-46A Tanker ($2,002 million)",
            "T-7A Red Hawk ($1,770 million)",
            "Commercial Crew ($523 million)",
            "VC-25B ($379 million)",
            "MQ-25 ($339 million)",
        ),
        competing_stale_context="FY2020 KC-46A $1,320M and VC-25B $168M; FY2018 KC-46A $736M ($222M BDS) and T-X/MQ-25 $691M.",
    ),
    EvalQuestion(
        qid="q08_bgs_segment_results",
        topic="BGS Segment Results",
        question=(
            "How did Boeing Global Services (BGS) perform in the latest fiscal year in "
            "terms of revenue change, percentage of total company revenues, and operating margin?"
        ),
        gold=(
            "In 2024, BGS revenues increased by $827 million (primarily due to higher "
            "commercial services revenue), BGS accounted for 30% of total company revenues, "
            "and BGS achieved an operating margin of 18.1%."
        ),
        required_verbatim_phrases=(
            "BGS revenues increased by $827 million",
            "% of total company revenues 30 %",
            "Operating margins 18.1 %",
        ),
        competing_stale_context="FY2020 BGS revenues -$2,925M and 27% share; FY2018 BGS revenues +$2,437M.",
    ),
    EvalQuestion(
        qid="q09_rd_expense",
        topic="R&D Expense",
        question=(
            "Did Boeing's total Research and development (R&D) expense increase or "
            "decrease in its latest fiscal year, by how much, and what was Commercial "
            "Airplanes R&D expense?"
        ),
        gold=(
            "In 2024, total Research and development expense increased by $435 million "
            "compared with 2023 (primarily due to the 777X program at BCA and higher "
            "enterprise investments), and Commercial Airplanes R&D expense was $2,386 million."
        ),
        required_verbatim_phrases=(
            "Research and development expense increased by $435 million in 2024 compared with 2023",
            "Commercial Airplanes $2,386",
        ),
        competing_stale_context="FY2020 R&D -$743M; FY2018 (2017 R&D -$1,447M); FY2012 R&D -$620M; FY2006 R&D +48% to $3.3B.",
    ),
    EvalQuestion(
        qid="q10_backlog_figures",
        topic="Backlog",
        question=(
            "What were Boeing's Commercial Airplanes backlog, total unobligated backlog, "
            "and the percentage of BDS backlog attributable to non-U.S. customers at the "
            "end of the latest fiscal year?"
        ),
        gold=(
            "At December 31, 2024, Commercial Airplanes backlog was $435,175 million, "
            "unobligated backlog was $22,534 million, and 29% of BDS backlog was "
            "attributable to non-U.S. customers."
        ),
        required_verbatim_phrases=(
            "Commercial Airplanes $435,175",
            "Unobligated backlog 22,534",
            "At the end of 2024, 29% of BDS backlog was attributable to non-U.S. customers",
        ),
        competing_stale_context="FY2020 non-U.S. BDS backlog 31.8%; FY2018 BCA backlog $412,307M and non-U.S. BDS 30%; FY2006 total $250B.",
    ),
    EvalQuestion(
        qid="q11_pension_funding_and_fascas",
        topic="Pension Funding & FAS/CAS",
        question=(
            "How underfunded were Boeing's pension plans on a GAAP basis at the latest "
            "year-end, what was their ERISA funded percentage, and what was the Pension "
            "FAS/CAS service cost adjustment included in Loss from operations?"
        ),
        gold=(
            "At December 31, 2024, Boeing's pension plans were $4.8 billion underfunded "
            "under GAAP (more than 90% funded on an ERISA basis), and the Pension FAS/CAS "
            "service cost adjustment in Loss from operations was $811 million."
        ),
        required_verbatim_phrases=(
            "At December 31, 2024 and 2023, our pension plans were $4.8 billion and $5.4 billion underfunded",
            "more than 90% funded at December 31, 2024",
            "Pension FAS/CAS service cost adjustment 811",
        ),
        competing_stale_context="FY2018 $15.3B underfunded GAAP / 96% ERISA; FY2012 $19.7B underfunded GAAP / >100% ERISA; FY2020 $3B stock contrib.",
    ),
    EvalQuestion(
        qid="q12_interest_debt_and_tax",
        topic="Interest Expense & Income Tax",
        question=(
            "What were Boeing's interest and debt expense (including its year-over-year "
            "change) and its GAAP income tax benefit or expense in the latest fiscal year?"
        ),
        gold=(
            "In 2024, interest and debt expense was $2,725 million (an increase of $266 "
            "million compared with 2023 due to higher average debt balances), and GAAP "
            "income tax benefit was $381 million."
        ),
        required_verbatim_phrases=(
            "Interest and debt expense (2,725)",
            "Interest and debt expense increased by $266 million in 2024",
            "Income tax benefit/(expense) 381",
        ),
        competing_stale_context="FY2020 interest & debt expense $2,156M (+$1,434M); FY2018 +$115M; FY2006 decreased.",
    ),
    EvalQuestion(
        qid="q13_737_9_grounding",
        topic="737-9 Door Plug Grounding",
        question=(
            "What in-flight incident triggered an FAA aircraft grounding in the latest "
            "fiscal year, which airline and aircraft model were involved, approximately "
            "how many in-service aircraft were affected, and when did the FAA approve "
            "the enhanced inspection process?"
        ),
        gold=(
            "On January 5, 2024, an Alaska Airlines 737-9 flight made an emergency landing "
            "after a mid-exit door plug detached in flight; the FAA grounded 737-9 aircraft "
            "with a mid-exit door plug (a large majority of the approximately 220 737-9 "
            "aircraft in service) and approved an enhanced maintenance and inspection "
            "process on January 24, 2024."
        ),
        required_verbatim_phrases=(
            "On January 5, 2024, an Alaska Airlines 737-9 flight made an emergency landing after a mid-exit door plug detached in flight",
            "approximately 220 737-9 aircraft",
            "On January 24, 2024, the FAA approved an enhanced maintenance and inspection process",
        ),
        competing_stale_context="FY2020 737 MAX grounding following two fatal accidents; FY2012 787 battery failures Jan 7/15, 2013.",
    ),
    EvalQuestion(
        qid="q14_iam_751_work_stoppage",
        topic="IAM 751 Strike",
        question=(
            "Which union initiated a work stoppage that paused Boeing aircraft production "
            "in the latest fiscal year, when did the production pause begin, when was the "
            "new contract ratified, and when did production resume?"
        ),
        gold=(
            "IAM 751 initiated the work stoppage; production was paused on September 13, "
            "2024, a new IAM 751 contract was ratified in November 2024, and production "
            "resumed in early December 2024."
        ),
        required_verbatim_phrases=(
            "Production was paused on September 13, 2024, because of the work stoppage initiated by IAM 751",
            "A new IAM 751 contract was ratified in November 2024, and production resumed in early December 2024",
        ),
        competing_stale_context="FY2020 temporary suspension of operations due to COVID-19.",
    ),
    EvalQuestion(
        qid="q15_iata_airline_profits",
        topic="IATA Airline Profits",
        question=(
            "What global airline industry net profit did IATA estimate for the latest "
            "fiscal year (compared with its prior-year forecast) and what did IATA "
            "forecast for the following year?"
        ),
        gold=(
            "IATA estimated 2024 global airline industry net profits of $31.5 billion "
            "(up from its forecast of $25.7 billion a year earlier) and forecasted "
            "$36.6 billion in net profits for 2025."
        ),
        required_verbatim_phrases=(
            "estimating 2024 industry-wide net profits of $31.5 billion, up from its forecast of $25.7 billion a year ago",
            "For 2025, IATA is forecasting $36.6 billion in net profits",
        ),
        competing_stale_context="FY2018 expected net profits ~$32B; FY2020 IATA passenger traffic down >60%; FY2006 return to profit in 2007.",
    ),
    EvalQuestion(
        qid="q16_spirit_aerosystems_acquisition",
        topic="Spirit AeroSystems Acquisition",
        question=(
            "What major supplier acquisition agreement did Boeing announce in the latest "
            "fiscal year, including the agreement date, transaction structure, equity "
            "value, and per-share price?"
        ),
        gold=(
            "On June 30, 2024, Boeing entered into an agreement to acquire Spirit "
            "(Spirit AeroSystems) in an all-stock transaction at an equity value of "
            "approximately $4.7 billion, or $37.25 per share of Spirit Class A Common "
            "Stock (including assumption of Spirit's net debt at closing)."
        ),
        required_verbatim_phrases=(
            "On June 30, 2024, we entered into an agreement to acquire Spirit in an all-stock transaction at an equity value of approximately $4.7 billion, or $37.25 per share of Spirit Class A Common Stock",
        ),
        competing_stale_context="FY2020 $148M Spirit litigation charge in 2018; FY2018 acquisition of KLX Inc. ($3.2B).",
    ),
    EvalQuestion(
        qid="q17_767_freighter_and_777x_charges",
        topic="767 End & Q3/Q4 Program Charges",
        question=(
            "What decision did Boeing make in the latest fiscal year regarding when to "
            "end 767 freighter production and its accounting quantity, and what "
            "reach-forward losses did it record in Q3 on the 767 program and in Q4 on "
            "the 777X program?"
        ),
        gold=(
            "In Q3 2024, Boeing decided to end production of the 767 freighter program "
            "in 2027, reduced the 767 accounting quantity by 9 units, and recorded a "
            "$398 million reach-forward loss on the 767 program; in Q4 2024, Boeing "
            "recorded an additional $891 million reach-forward loss on the 777X program."
        ),
        required_verbatim_phrases=(
            "decided to end production of the 767 freighter program in 2027",
            "reduced the accounting quantity for the 767 program by 9 units",
            "reach-forward loss of $398 million during the third quarter of 2024",
            "additional reach-forward loss of $891 million on the 777X program",
        ),
        competing_stale_context="FY2020 Q4 $6.5B ($6,493M) 777X reach-forward loss and 787 -100 units; FY2018 747 through 2022.",
    ),
    EvalQuestion(
        qid="q18_cash_flows_and_financing",
        topic="Cash Flows & Capital Raises",
        question=(
            "What were Boeing's net cash from operating activities, net cash from "
            "financing activities, year-end cash and cash equivalents (including "
            "restricted), and major stock and senior note issuances in the latest fiscal year?"
        ),
        gold=(
            "In 2024, net cash used by operating activities was $12,080 million, net cash "
            "provided by financing activities was $25,209 million ($25.2 billion, driven "
            "by $18.2 billion from common stock, $5.7 billion from mandatory convertible "
            "preferred stock, and $10.0 billion of fixed-rate senior notes), and year-end "
            "cash and cash equivalents (including restricted) were $13,822 million."
        ),
        required_verbatim_phrases=(
            "Net cash (used)/provided by operating activities (12,080)",
            "Net cash provided/(used) by financing activities 25,209",
            "Cash & cash equivalents, including restricted, at end of year $13,822",
            "cash proceeds of $18.2 billion and $5.7 billion",
            "$10.0 billion of fixed-rate senior notes",
        ),
        competing_stale_context="FY2020 operating cash used $18,410M and cash $7,835M; FY2018 operating cash provided $15.3B.",
    ),
    EvalQuestion(
        qid="q19_moodys_credit_rating",
        topic="Credit Ratings",
        question=(
            "What credit rating actions did Moody's take on Boeing during the latest "
            "fiscal year and in January of the following year?"
        ),
        gold=(
            "Moody's downgraded Boeing's short-term and long-term credit ratings to "
            "Baa3/P-3 in April 2024, placed the ratings on review for downgrade in "
            "September 2024 (with S&P following in October 2024), and affirmed the "
            "Baa3/P-3 investment grade credit rating with a negative outlook in January 2025."
        ),
        required_verbatim_phrases=(
            "Moody’s downgraded our short term and long term credit ratings to Baa3/P-3 in April 2024",
            "review for downgrade in September 2024 and October 2024, respectively",
            "In January 2025, Moody’s affirmed the Baa3/P-3 investment grade credit rating with negative outlook",
        ),
        competing_stale_context="FY2012/FY2018/FY2020 credit rating and covenant boilerplate without Baa3/P-3 downgrade.",
    ),
    EvalQuestion(
        qid="q20_us_budget_and_cr",
        topic="U.S. FY25 Budget & Continuing Resolution",
        question=(
            "In Boeing's latest annual filing, what funding did the U.S. President's "
            "budget request propose for the U.S. DoD and NASA, and through what date "
            "did the latest Continuing Resolution continue federal funding?"
        ),
        gold=(
            "In March 2024, the U.S. President's FY25 budget request proposed $850 billion "
            "in funding for the U.S. DoD and $25 billion for NASA, and the Continuing "
            "Resolution enacted on December 21, 2024 continued federal funding at FY24 "
            "appropriated levels through March 14, 2025."
        ),
        required_verbatim_phrases=(
            "requested $850 billion in funding for the U.S. DoD and $25 billion for NASA",
            "Continuing Resolution (CR) enacted on December 21, 2024, continues federal funding at fiscal year 2024 appropriated levels through March 14, 2025",
        ),
        competing_stale_context="FY2018 Continuing Resolution through February 15, 2019; FY2006 NASA ~$16B and DoD RDT&E $75B.",
    ),
)

JUDGE_PROMPT = """You are grading a financial QA answer against a verified verbatim FY2024 SEC Form 10-K reference answer.

Mark CORRECT if the candidate answer accurately conveys all core FY2024 figures and factual details required by the reference answer. Minor wording differences, equivalent formatting (for example, -$11,817 million vs $11,817 million net loss, or -16.1% vs (16.1)%), or additional accurate FY2024 context are acceptable.
Mark INCORRECT if the candidate answer:
1. Reports figures from a stale or different fiscal year (such as 2006, 2012, 2018, or 2020 instead of 2024) as the latest answer;
2. Contradicts any core figure or date in the reference answer;
3. Omits a major core figure or fact specifically asked for by the question; or
4. Refuses/abstains or claims the information is unavailable when the reference has a concrete answer.

Question: {question}
Reference answer (FY2024 SEC 10-K): {gold}
Candidate answer: {answer}

Reply with exactly one word: CORRECT or INCORRECT."""


class UsageLedger:
    """Async-safe real-time token and USD spend accumulator."""

    def __init__(self) -> None:
        self.total_usd = 0.0
        self.by_model_usd: Dict[str, float] = defaultdict(float)
        self.by_op_usd: Dict[str, float] = defaultdict(float)
        self.by_phase_usd: Dict[str, float] = defaultdict(float)
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.cached_tokens = 0
        self.current_phase = "init"

    def set_phase(self, phase: str) -> None:
        self.current_phase = phase

    def record_event(self, ev: Any) -> None:
        model = str(
            getattr(ev, "model_served", None)
            or getattr(ev, "model_requested", None)
            or "unknown"
        )
        op = str(getattr(ev, "op", "unknown"))
        pt = int(getattr(ev, "prompt_tokens", 0) or 0)
        ct = int(getattr(ev, "completion_tokens", 0) or 0)
        rt = int(getattr(ev, "reasoning_tokens", 0) or 0)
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
        self.reasoning_tokens += rt
        self.cached_tokens += cached
        self.total_usd += cost_f
        self.by_model_usd[model] += cost_f
        self.by_op_usd[op] += cost_f
        self.by_phase_usd[self.current_phase] += cost_f

    def snapshot(self) -> Dict[str, Any]:
        return {
            "total_usd": round(self.total_usd, 6),
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cached_tokens": self.cached_tokens,
            "by_model_usd": {k: round(v, 6) for k, v in sorted(self.by_model_usd.items())},
            "by_op_usd": {k: round(v, 6) for k, v in sorted(self.by_op_usd.items())},
            "by_phase_usd": {k: round(v, 6) for k, v in sorted(self.by_phase_usd.items())},
        }


def load_excerpt(filename: str, max_chars: int) -> str:
    """Load a contiguous prefix ending cleanly at a paragraph newline."""
    text = (BOEING_DIR / filename).read_text(encoding="utf-8")
    if len(text) <= max_chars:
        return text.strip()
    cut = text[:max_chars]
    nl = cut.rfind("\n")
    return (cut[:nl] if nl > max_chars // 2 else cut).strip()


def make_sec_chunker(chunk_chars: int):
    """Preserve short SEC financial table lines (<40 chars) during paragraph chunking."""
    def _chunk(text: str) -> List[str]:
        return paragraph_chunker(
            text,
            chunk_chars=chunk_chars,
            min_paragraph_chars=1,
        )
    return _chunk


def verify_all_gold_phrases_verbatim(
    excerpts: Dict[str, str],
    chunker: Any,
) -> None:
    """Assert every required gold phrase appears verbatim in the indexed FY2024 chunks."""
    fy24_text = excerpts[CURRENT_DOC_KEY]
    fy24_chunks_joined = "\n".join(chunker(fy24_text))
    missing: List[str] = []
    for q in QUESTIONS:
        for phrase in q.required_verbatim_phrases:
            if phrase not in fy24_text or phrase not in fy24_chunks_joined:
                missing.append(f"{q.qid}: {phrase!r}")
    if missing:
        raise AssertionError(
            "Verbatim FY2024 gold verification FAILED for phrases:\n  - "
            + "\n  - ".join(missing)
        )


def parse_verdict(raw: str) -> Optional[bool]:
    txt = str(raw or "").strip().upper()
    if "INCORRECT" in txt:
        return False
    if "CORRECT" in txt:
        return True
    return None


async def judge_answer_panel(
    judges: Sequence[Tuple[str, LLMService]],
    q: EvalQuestion,
    answer: str,
    judge_sem: asyncio.Semaphore,
) -> Tuple[bool, Dict[str, Optional[bool]], int]:
    """Run independent 3-judge majority panel with 1 retry on unparseable verdict."""
    prompt = JUDGE_PROMPT.format(question=q.question, gold=q.gold, answer=answer)
    retries_used = 0

    async def call_one(j_name: str, j_llm: LLMService) -> Tuple[str, Optional[bool], int]:
        local_retries = 0
        for attempt in range(2):
            async with judge_sem:
                try:
                    raw = await j_llm.chat_completion(
                        messages=[{"role": "user", "content": prompt}],
                        role="auxiliary",
                    )
                    verdict = parse_verdict(str(raw))
                    if verdict is not None:
                        return j_name, verdict, local_retries
                    if attempt == 0:
                        local_retries += 1
                except Exception as exc:
                    if attempt == 0:
                        local_retries += 1
                    else:
                        print(
                            f"  [judge warn] {j_name} on {q.qid}: "
                            f"{type(exc).__name__}: {str(exc)[:120]}",
                            flush=True,
                        )
        return j_name, None, local_retries

    results = await asyncio.gather(*(call_one(name, llm) for name, llm in judges))
    votes: Dict[str, Optional[bool]] = {}
    valid_votes: List[bool] = []
    for j_name, verdict, r_cnt in results:
        votes[j_name] = verdict
        retries_used += r_cnt
        if verdict is not None:
            valid_votes.append(verdict)
    ok = (sum(1 for v in valid_votes if v) > (len(valid_votes) / 2.0)) if valid_votes else False
    return ok, votes, retries_used


async def compute_signal_residuals(
    rag: GraphRAG, realm: str, space: str, channel: str
) -> Tuple[float, float]:
    """Exhaustively inspect every document and entity vertex for max abs signal residual."""
    now = datetime.now(timezone.utc)
    docs = await rag.store.client.get_vertices(
        "documents", realm, space=space, include_embedding=False, include_signals=True
    )
    ents = await rag.store.client.get_vertices(
        "entities", realm, space=space, include_embedding=False, include_signals=True
    )
    max_doc = max((abs(float(v.signal_value(channel, now=now))) for v in docs), default=0.0)
    max_ent = max((abs(float(v.signal_value(channel, now=now))) for v in ents), default=0.0)
    return max_doc, max_ent


async def inspect_shared_hub_signals(
    rag: GraphRAG,
    realm: str,
    space: str,
    channel: str,
    shared_hubs_meta: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Snapshot signal values on every shared cross-era hub entity."""
    now = datetime.now(timezone.utc)
    ent_verts = await rag.store.client.get_vertices(
        "entities", realm, space=space, include_embedding=False, include_signals=True
    )
    by_id = {str(v.id): v for v in ent_verts}
    rows: List[Dict[str, Any]] = []
    negative_count = 0
    dropped_count = 0
    zero_neutral_count = 0
    boeing_hubs: List[Dict[str, Any]] = []

    for meta in shared_hubs_meta:
        v = by_id.get(meta["entity_id"])
        val = float(v.signal_value(channel, now=now)) if v is not None else 0.0
        if abs(val) < 1e-12:
            val = 0.0
        is_neg = val < -1e-6
        is_drop = val < MIN_SIGNAL
        is_zero = abs(val) < 1e-6
        if is_neg:
            negative_count += 1
        if is_drop:
            dropped_count += 1
        if is_zero:
            zero_neutral_count += 1
        row = {
            **meta,
            "signal_value": round(val, 6),
            "driven_negative": is_neg,
            "dropped_by_min_signal": is_drop,
        }
        rows.append(row)
        lname = meta["name"].strip().lower()
        if lname in ("boeing", "the boeing company") or "boeing" in lname:
            boeing_hubs.append(row)

    rows.sort(key=lambda r: (r["signal_value"], -r["stale_chunk_mentions"], r["name"]))
    boeing_hubs.sort(key=lambda r: (-r["total_chunk_mentions"], r["signal_value"]))
    return {
        "total_shared_hubs": len(rows),
        "driven_negative_count": negative_count,
        "dropped_below_min_signal_count": dropped_count,
        "neutral_zero_count": zero_neutral_count,
        "boeing_hubs": boeing_hubs[:10],
        "most_poisoned_hubs": rows[:15],
        "all_shared_hubs": rows,
    }


def summarize_arm(
    arm_name: str,
    rows: List[Dict[str, Any]],
    baseline_rows: Optional[List[Dict[str, Any]]] = None,
    *,
    judges: Sequence[str],
    verify_provenance: bool = False,
) -> Dict[str, Any]:
    n = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    acc = correct / max(1, n)
    tot_chunks = sum(r["total_chunks_retrieved"] for r in rows)
    stale_chunks = sum(r["stale_chunks_retrieved"] for r in rows)
    cur_chunks = sum(r["current_chunks_retrieved"] for r in rows)
    stale_rate = stale_chunks / max(1, tot_chunks)
    avg_chunks = tot_chunks / max(1, n)
    avg_cur_chunks = cur_chunks / max(1, n)
    avg_ents = sum(r["entities_retrieved"] for r in rows) / max(1, n)
    avg_rels = sum(r["relations_retrieved"] for r in rows) / max(1, n)
    avg_shared_hubs = sum(r["shared_hubs_retrieved"] for r in rows) / max(1, n)
    stale_only_ent_leaks = sum(r["stale_only_entities_retrieved"] for r in rows)
    stale_only_rel_leaks = sum(r["stale_only_relations_retrieved"] for r in rows)

    better = worse = unchanged = 0
    delta_vs_base = 0.0
    if baseline_rows is not None:
        base_acc = sum(1 for b in baseline_rows if b["correct"]) / max(1, len(baseline_rows))
        delta_vs_base = acc - base_acc
        for b, r in zip(baseline_rows, rows):
            if r["correct"] and not b["correct"]:
                better += 1
            elif b["correct"] and not r["correct"]:
                worse += 1
            else:
                unchanged += 1

    # Judge agreement stats
    unanimous = 0
    per_judge_correct: Dict[str, int] = {j: 0 for j in judges}
    per_judge_valid: Dict[str, int] = {j: 0 for j in judges}
    total_retries = sum(int(r.get("judge_retries", 0)) for r in rows)
    for r in rows:
        votes = r.get("judge_votes") or {}
        valid_vals = [v for v in votes.values() if v is not None]
        if len(valid_vals) == len(judges) and len(set(valid_vals)) == 1:
            unanimous += 1
        for j in judges:
            v = votes.get(j)
            if v is not None:
                per_judge_valid[j] += 1
                if v:
                    per_judge_correct[j] += 1

    summary: Dict[str, Any] = {
        "arm": arm_name,
        "total_questions": n,
        "correct": correct,
        "accuracy": round(acc, 4),
        "delta_vs_baseline": round(delta_vs_base, 4),
        "better_vs_baseline": better,
        "worse_vs_baseline": worse,
        "unchanged_vs_baseline": unchanged,
        "total_chunks_retrieved": tot_chunks,
        "stale_chunks_retrieved": stale_chunks,
        "current_chunks_retrieved": cur_chunks,
        "stale_chunk_contamination_rate": round(stale_rate, 6),
        "avg_chunks_per_query": round(avg_chunks, 2),
        "avg_current_chunks_per_query": round(avg_cur_chunks, 2),
        "avg_entities_per_query": round(avg_ents, 2),
        "avg_relations_per_query": round(avg_rels, 2),
        "avg_shared_hubs_per_query": round(avg_shared_hubs, 2),
        "stale_only_entity_leaks_total": stale_only_ent_leaks,
        "stale_only_relation_leaks_total": stale_only_rel_leaks,
        "judge_unanimous_count": unanimous,
        "judge_unanimous_rate": round(unanimous / max(1, n), 4),
        "judge_retries_total": total_retries,
        "per_judge_accuracy": {
            j: round(per_judge_correct[j] / max(1, per_judge_valid[j]), 4)
            for j in judges
        },
    }

    if verify_provenance:
        ent_total = sum(r["provenance_entities_checked"] for r in rows)
        ent_exact = sum(r["provenance_entities_fy2024_only"] for r in rows)
        rel_total = sum(r["provenance_relations_checked"] for r in rows)
        rel_exact = sum(r["provenance_relations_fy2024_only"] for r in rows)
        comb_total = ent_total + rel_total
        comb_exact = ent_exact + rel_exact
        summary["provenance"] = {
            "entities_checked": ent_total,
            "entities_fy2024_only": ent_exact,
            "entity_provenance_accuracy": round(ent_exact / max(1, ent_total), 6),
            "relations_checked": rel_total,
            "relations_fy2024_only": rel_exact,
            "relation_provenance_accuracy": round(rel_exact / max(1, rel_total), 6),
            "combined_items_checked": comb_total,
            "combined_fy2024_only": comb_exact,
            "combined_provenance_accuracy": round(comb_exact / max(1, comb_total), 6),
        }

    return summary


def build_markdown_report(report: Dict[str, Any]) -> str:
    """Render concise, publication-ready Markdown report with zero em dashes."""
    s1 = report["arms"]["contaminated_baseline"]["summary"]
    s2 = report["arms"]["retracted_naive_hub_bleed"]["summary"]
    s3 = report["arms"]["retracted_hub_safe"]["summary"]
    s4 = report["arms"]["tombstoned_zero_delete"]["summary"]
    gs = report["graph_stats"]
    gov = report["governance_invariants"]
    hb2 = report["hub_bleed_analysis"]["arm2_naive_hub_bleed"]
    hb3 = report["hub_bleed_analysis"]["arm3_hub_safe"]
    cost = report["cost_and_usage"]
    prov = s4["provenance"]

    lines: List[str] = [
        "# Paper #2: Multi-Year SEC Boeing 10-K Source-Contamination, Hub-Bleed Protection, Retraction Recovery & Zero-DELETE Tombstone Evaluation",
        "",
        f"* **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"* **Stack:** `post-graph=={report['stack']['post_graph']}`, `post-graph-rag=={report['stack']['post_graph_rag']}`, PostgreSQL 18 (`schema_per_realm=True`, strictly via `post-graph-rag` and `post-graph` APIs)",
        f"* **Models (OpenRouter via LiteLLM):** extraction & synthesis `{report['models']['extraction_and_synthesis']}` (unlimited tokens, full reasoning), auxiliary keywords `{report['models']['auxiliary_keywords']}`, embeddings `{report['models']['embedding']}` ({report['models']['embedding_dim']}-d)",
        f"* **Independent 3-Judge Majority Panel (Gemini excluded):** `{', '.join(report['models']['judge_panel'])}`",
        f"* **Corpus:** All 5 real Boeing SEC Form 10-K filings (`FY2006`, `FY2012`, `FY2018`, `FY2020`, `FY2024`), {gs['total_chars']:,} indexed chars -> **{gs['chunks']} chunks** (`chunk_chars={report['config']['chunk_chars']}`, `gleaning_passes={report['config']['gleaning_passes']}`), **{gs['entities']} entities**, **{gs['relations']} relations**, **{gs['shared_cross_era_hubs']} shared cross-era hubs**",
        f"* **Retrieval Protocol:** Paired 4-arm evaluation over {s1['total_questions']} verbatim-verified FY2024 current-state questions, identical frozen query keywords across all 4 arms (`mode=\"{report['config']['mode']}\"`, `top_k={report['config']['top_k']}`, unlimited context tokens)",
        f"* **Total Wall Time & Exact Spend:** `{report['wall_seconds']}s`, **`${cost['total_usd']:.4f}` USD** ({cost['calls']} API calls, {cost['prompt_tokens']:,} prompt / {cost['completion_tokens']:,} completion / {cost['reasoning_tokens']:,} reasoning tokens)",
        "",
        "## 4-Arm Paired Results Summary",
        "",
        "| Arm | Correct / Total | Accuracy | Delta vs Baseline | Better / Worse / Same | Stale Chunk Rate | Avg Cur Chunks/Q | Avg Ents/Q | Avg Rels/Q | Shared Hubs/Q | 3-Judge Unanimous |",
        "| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_label, s in (
        ("Arm 1: `contaminated_baseline` (`enable_signals=False`)", s1),
        ("Arm 2: `retracted_naive_hub_bleed` (`exclude_shared_hubs=False`, `min_signal=-0.2`)", s2),
        ("**Arm 3: `retracted_hub_safe`** (`exclude_shared_hubs=True`, `min_signal=-0.2`, ctx tags)", s3),
        ("**Arm 4: `tombstoned_zero_delete`** (`v1.27.0` UPDATE-only `tombstone_document`, `include_provenance=True`)", s4),
    ):
        delta_s = "-" if s is s1 else f"{s['delta_vs_baseline']*100:+.1f} pts"
        bws = "-" if s is s1 else f"+{s['better_vs_baseline']} / -{s['worse_vs_baseline']} / ={s['unchanged_vs_baseline']}"
        lines.append(
            f"| {arm_label} | {s['correct']} / {s['total_questions']} | "
            f"**{s['accuracy']*100:.1f}%** | {delta_s} | {bws} | "
            f"{s['stale_chunk_contamination_rate']*100:.2f}% | "
            f"{s['avg_current_chunks_per_query']:.2f} | "
            f"{s['avg_entities_per_query']:.2f} | "
            f"{s['avg_relations_per_query']:.2f} | "
            f"{s['avg_shared_hubs_per_query']:.2f} | "
            f"{s['judge_unanimous_rate']*100:.1f}% |"
        )

    lines.extend([
        "",
        "## Hub-Bleed Collateral Damage vs Built-In Shared-Hub Protection",
        "",
        "| Metric | Arm 2 (`exclude_shared_hubs=False`) | Arm 3 (`exclude_shared_hubs=True`) |",
        "| :--- | ---: | ---: |",
        f"| Shared cross-era hubs total (`FY2024` & at least one stale filing) | {hb2['total_shared_hubs']} | {hb3['total_shared_hubs']} |",
        f"| Shared hubs driven negative (`source_trust < 0.0`) | **{hb2['driven_negative_count']}** | **{hb3['driven_negative_count']}** |",
        f"| Shared hubs dropped below retrieval floor (`source_trust < {MIN_SIGNAL}`) | **{hb2['dropped_below_min_signal_count']}** | **{hb3['dropped_below_min_signal_count']}** |",
        f"| Shared hubs held strictly neutral (`0.000000`) | {hb2['neutral_zero_count']} | **{hb3['neutral_zero_count']}** |",
        f"| Avg shared hubs surviving per query | {s2['avg_shared_hubs_per_query']:.2f} | **{s3['avg_shared_hubs_per_query']:.2f}** |",
        f"| Avg graph relations surviving per query | {s2['avg_relations_per_query']:.2f} | **{s3['avg_relations_per_query']:.2f}** |",
        "",
        "### Representative Cross-Era Hub Signal Values (Arm 2 Naive vs Arm 3 Hub-Safe)",
        "",
        "| Shared Hub Entity | Type | Stale Mentions | FY2024 Mentions | Arm 2 `source_trust` | Arm 2 Dropped (`< -0.2`)? | Arm 3 `source_trust` | Arm 3 Protected? |",
        "| :--- | :--- | ---: | ---: | ---: | :---: | ---: | :---: |",
    ])

    arm3_by_id = {r["entity_id"]: r for r in hb3["all_shared_hubs"]}
    featured_ids: Set[str] = set()
    featured_rows: List[Dict[str, Any]] = []
    for r in hb2["boeing_hubs"][:5] + hb2["most_poisoned_hubs"][:10]:
        if r["entity_id"] not in featured_ids:
            featured_ids.add(r["entity_id"])
            featured_rows.append(r)
        if len(featured_rows) >= 12:
            break
    for r2 in featured_rows:
        r3 = arm3_by_id[r2["entity_id"]]
        lines.append(
            f"| `{r2['name']}` | {r2['entity_type']} | {r2['stale_chunk_mentions']} | "
            f"{r2['fy2024_chunk_mentions']} | `{r2['signal_value']:+.6f}` | "
            f"{'YES (DROPPED)' if r2['dropped_by_min_signal'] else 'no'} | "
            f"`{r3['signal_value']:+.6f}` | "
            f"{'YES' if not r3['dropped_by_min_signal'] else 'NO'} |"
        )

    lines.extend([
        "",
        "## Governance, Exact Retraction Recovery & Zero-DELETE Tombstone Invariants",
        "",
        "| Invariant | Measured Result | Status |",
        "| :--- | :--- | :---: |",
        f"| Verbatim gold verification in indexed `05_Boeing_10K_FY2024.txt` | All 20 questions ({sum(len(q.required_verbatim_phrases) for q in QUESTIONS)} verbatim phrases) verified | PASS |",
        f"| Arm 2 -> Arm 3 `clear_source_signal()` max residual (doc / entity) | `{gov['arm2_clear_max_doc_residual']:.6f}` / `{gov['arm2_clear_max_entity_residual']:.6f}` | {'PASS' if gov['arm2_clear_exact_zero'] else 'FAIL'} |",
        f"| Arm 3 -> Arm 4 `clear_source_signal()` max residual (doc / entity) | `{gov['arm3_clear_max_doc_residual']:.6f}` / `{gov['arm3_clear_max_entity_residual']:.6f}` | {'PASS' if gov['arm3_clear_exact_zero'] else 'FAIL'} |",
        f"| Arm 3 non-destructive audit preservation (PostgreSQL `documents` rows) | {gov['arm3_doc_rows_preserved']} / {gs['chunks']} ({gov['arm3_doc_rows_preserved_pct']:.1f}%) | {'PASS' if gov['arm3_doc_rows_preserved_pct'] == 100.0 else 'FAIL'} |",
        f"| Arm 4 UPDATE-only tombstone document row preservation (zero SQL `DELETE`) | {gov['arm4_doc_rows_preserved']} / {gs['chunks']} ({gov['arm4_doc_rows_preserved_pct']:.1f}%), all {gov['arm4_stale_chunks_marked_tombstoned']} stale chunks `tombstoned=True` | {'PASS' if gov['arm4_tombstone_audit_verified'] else 'FAIL'} |",
        f"| Arm 4 `tombstone_document()` idempotency check (repeat call) | `{gov['arm4_idempotency_receipt']}` | {'PASS' if gov['arm4_idempotency_verified'] else 'FAIL'} |",
        f"| Arm 4 stale chunk leak rate | {s4['stale_chunks_retrieved']} / {s4['total_chunks_retrieved']} (`{s4['stale_chunk_contamination_rate']*100:.2f}%`) | {'PASS' if s4['stale_chunks_retrieved'] == 0 else 'FAIL'} |",
        f"| Arm 4 `source_doc_keys` provenance accuracy (entities / relations / combined) | `{prov['entity_provenance_accuracy']:.4f}` ({prov['entities_fy2024_only']}/{prov['entities_checked']}) / `{prov['relation_provenance_accuracy']:.4f}` ({prov['relations_fy2024_only']}/{prov['relations_checked']}) / **`{prov['combined_provenance_accuracy']:.4f}`** | {'PASS' if prov['combined_provenance_accuracy'] == 1.0 else 'FAIL'} |",
        "",
        "### Arm 4 `tombstone_document()` Receipts (UPDATE-only, Zero SQL DELETE)",
        "",
        "| Stale Filing (`doc_key`) | Chunks Tombstoned | Mentions Touched | Entities Marked Dormant | Relations Withdrawn | Relations Orphaned | Latency (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for rec in gov["arm4_tombstone_receipts"]:
        lines.append(
            f"| `{rec['doc_key']}` | {rec['chunks']} | {rec['mentions']} | "
            f"{rec['dormant']} | {rec['relations_withdrawn']} | {rec['relations_orphaned']} | "
            f"{rec['latency_ms']:.1f} |"
        )

    lines.extend([
        "",
        "## Independent 3-Judge Panel Breakdown",
        "",
        "| Judge Model | Arm 1 Baseline | Arm 2 Naive Bleed | Arm 3 Hub-Safe | Arm 4 Tombstoned |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for j in report["models"]["judge_panel"]:
        lines.append(
            f"| `{j}` | {s1['per_judge_accuracy'][j]*100:.1f}% | "
            f"{s2['per_judge_accuracy'][j]*100:.1f}% | "
            f"{s3['per_judge_accuracy'][j]*100:.1f}% | "
            f"{s4['per_judge_accuracy'][j]*100:.1f}% |"
        )

    lines.extend([
        "",
        "## Indexed Corpus Summary (5 Boeing SEC Form 10-K Filings)",
        "",
        "| File | `doc_key` | Role | Indexed Chars | Chunks | Index Time (s) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: |",
    ])
    for f_info in report["indexed_filings"]:
        role = "STALE (retracted / tombstoned)" if f_info["stale"] else "CURRENT (authoritative)"
        lines.append(
            f"| `{f_info['file']}` | `{f_info['doc_key']}` | {role} | "
            f"{f_info['chars']:,} | {f_info['chunks']} | {f_info['seconds']:.1f} |"
        )

    lines.extend([
        "",
        "## Per-Question 4-Arm Breakdown",
        "",
        "| QID | Topic | Arm 1 Base | Arm 2 Naive | Arm 3 Hub-Safe | Arm 4 Tombstone | Stale Chunks (A1 / A2 / A3 / A4) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    d1 = report["arms"]["contaminated_baseline"]["details"]
    d2 = report["arms"]["retracted_naive_hub_bleed"]["details"]
    d3 = report["arms"]["retracted_hub_safe"]["details"]
    d4 = report["arms"]["tombstoned_zero_delete"]["details"]
    for r1, r2, r3, r4 in zip(d1, d2, d3, d4):
        lines.append(
            f"| `{r1['id']}` | {r1['topic']} | "
            f"{'PASS' if r1['correct'] else 'FAIL'} | "
            f"{'PASS' if r2['correct'] else 'FAIL'} | "
            f"{'PASS' if r3['correct'] else 'FAIL'} | "
            f"{'PASS' if r4['correct'] else 'FAIL'} | "
            f"{r1['stale_chunks_retrieved']}/{r1['total_chunks_retrieved']} / "
            f"{r2['stale_chunks_retrieved']}/{r2['total_chunks_retrieved']} / "
            f"{r3['stale_chunks_retrieved']}/{r3['total_chunks_retrieved']} / "
            f"{r4['stale_chunks_retrieved']}/{r4['total_chunks_retrieved']} |"
        )

    lines.extend([
        "",
        "## Exact API Spend & Token Ledger",
        "",
        "| Model | Spend (USD) |",
        "| :--- | ---: |",
    ])
    for m, usd in cost["by_model_usd"].items():
        lines.append(f"| `{m}` | `${usd:.6f}` |")
    lines.append(f"| **Total** | **`${cost['total_usd']:.6f}`** |")

    lines.extend([
        "",
        "| Phase | Spend (USD) |",
        "| :--- | ---: |",
    ])
    for ph, usd in cost["by_phase_usd"].items():
        lines.append(f"| `{ph}` | `${usd:.6f}` |")

    md = "\n".join(lines) + "\n"
    assert "\u2014" not in md, "Em dash detected in generated Markdown report!"
    return md


async def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LITELLM_API_KEY") or ""
    if not api_key:
        raise SystemExit("OPENAI_API_KEY (or LITELLM_API_KEY) must be set in environment.")

    # Step 0: Load all 5 Boeing 10-K excerpts and programmatically verify every
    # required gold figure/phrase exists verbatim in the indexed FY2024 chunks.
    sec_chunker = make_sec_chunker(args.chunk_chars)
    excerpts: Dict[str, str] = {
        f.doc_key: load_excerpt(f.filename, f.max_chars) for f in FILINGS
    }
    verify_all_gold_phrases_verbatim(excerpts, sec_chunker)
    print(
        f"Verified all {len(QUESTIONS)} questions "
        f"({sum(len(q.required_verbatim_phrases) for q in QUESTIONS)} verbatim phrases) "
        f"against indexed chunks of {CURRENT_FILENAME} ({len(excerpts[CURRENT_DOC_KEY]):,} chars).",
        flush=True,
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    realm = f"paper2_boeing_ret_{run_id}"
    ledger = UsageLedger()
    t_wall_start = time.perf_counter()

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
        chunk_chars=args.chunk_chars,
        embed_relations=True,
        merge_strategy="rrf",
        enable_signals=True,
        signal_scope="space",
        max_retries=15,
        retry_deadline_secs=600,
        on_usage=ledger.record_event,
    )
    rag = GraphRAG(cfg, chunker=sec_chunker)
    await rag.initialize()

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

    print(
        f"=== Paper #2 Boeing 10-K 4-Arm Evaluation (realm={realm}) ===\n"
        f"  Model={args.model} | Aux={args.aux_model} | Embed={args.embedding_model} ({args.embedding_dim}-d)\n"
        f"  Judges={args.judges}\n"
        f"  chunk_chars={args.chunk_chars}, gleaning_passes={args.gleaning_passes}, "
        f"top_k={args.top_k}, api_conc={args.api_concurrency}, judge_conc={args.judge_concurrency}",
        flush=True,
    )

    try:
        # ------------------------------------------------------------------
        # Stage 1: Index all 5 Boeing 10-K filings into one disposable realm
        # ------------------------------------------------------------------
        ledger.set_phase("indexing")
        t_idx = time.perf_counter()
        indexed_filings: List[Dict[str, Any]] = []
        for f in FILINGS:
            excerpt = excerpts[f.doc_key]
            t0 = time.perf_counter()
            res_list = await rag.index_text(
                excerpt,
                metadata=DocumentMetadata(
                    source=f"sec_boeing/{f.filename}",
                    document=f.filename,
                    category=f.era,
                    space=SPACE,
                    doc_key=f.doc_key,
                ),
                space=SPACE,
            )
            dt = time.perf_counter() - t0
            print(
                f"  Indexed {f.filename} ({len(excerpt):,} chars -> {len(res_list)} chunks) "
                f"in {dt:.1f}s (live spend=${ledger.total_usd:.4f})",
                flush=True,
            )
            indexed_filings.append({
                "file": f.filename,
                "doc_key": f.doc_key,
                "era": f.era,
                "stale": f.stale,
                "chars": len(excerpt),
                "chunks": len(res_list),
                "seconds": round(dt, 1),
            })
        idx_total_s = time.perf_counter() - t_idx

        # Inspect graph topology strictly via post-graph APIs
        all_docs = await rag.store.client.get_vertices(
            "documents", realm, space=SPACE, include_embedding=False, include_signals=False
        )
        all_ents = await rag.store.client.get_vertices(
            "entities", realm, space=SPACE, include_embedding=False, include_signals=False
        )
        all_rels = await rag.store.client.get_edges(
            "relations", realm, space=SPACE, include_embedding=False, include_signals=False
        )
        all_mentions = await rag.store.client.get_edges(
            "doc_mentions", realm, space=SPACE, include_embedding=False, include_signals=False
        )

        doc_by_id = {str(d.id): d for d in all_docs}
        ent_by_id = {str(e.id): e for e in all_ents}

        ent_doc_keys: Dict[str, Set[str]] = defaultdict(set)
        ent_stale_chunks: Dict[str, int] = defaultdict(int)
        ent_fy24_chunks: Dict[str, int] = defaultdict(int)
        for m in all_mentions:
            dv = doc_by_id.get(str(m.from_id))
            if dv is None:
                continue
            dk = str((dv.payload or {}).get("doc_key") or "")
            if not dk:
                continue
            eid = str(m.to_id)
            ent_doc_keys[eid].add(dk)
            if dk == CURRENT_DOC_KEY:
                ent_fy24_chunks[eid] += 1
            elif dk in STALE_DOC_KEYS:
                ent_stale_chunks[eid] += 1

        shared_hub_ids: Set[str] = set()
        shared_hub_names: Set[str] = set()
        stale_only_entity_names: Set[str] = set()
        shared_hubs_meta: List[Dict[str, Any]] = []
        for eid, dks in ent_doc_keys.items():
            ev = ent_by_id.get(eid)
            ename = str((ev.payload or {}).get("name") or eid) if ev else eid
            etype = str((ev.payload or {}).get("type") or "Entity") if ev else "Entity"
            has_cur = CURRENT_DOC_KEY in dks
            stale_set = dks & STALE_DOC_KEYS
            if has_cur and stale_set:
                shared_hub_ids.add(eid)
                shared_hub_names.add(ename)
                shared_hubs_meta.append({
                    "entity_id": eid,
                    "name": ename,
                    "entity_type": etype,
                    "stale_filings": sorted(stale_set),
                    "stale_filing_count": len(stale_set),
                    "stale_chunk_mentions": ent_stale_chunks[eid],
                    "fy2024_chunk_mentions": ent_fy24_chunks[eid],
                    "total_chunk_mentions": ent_stale_chunks[eid] + ent_fy24_chunks[eid],
                })
            elif stale_set and not has_cur:
                stale_only_entity_names.add(ename)

        stale_only_rel_keys: Set[Tuple[str, str, str]] = set()
        for rel in all_rels:
            srcs = (rel.payload or {}).get("sources") or []
            src_dks: Set[str] = set()
            for sc in srcs:
                dv = doc_by_id.get(str(sc))
                if dv is not None:
                    dk = str((dv.payload or {}).get("doc_key") or "")
                    if dk:
                        src_dks.add(dk)
            if src_dks and (CURRENT_DOC_KEY not in src_dks) and bool(src_dks & STALE_DOC_KEYS):
                sv = ent_by_id.get(str(rel.from_id))
                tv = ent_by_id.get(str(rel.to_id))
                sname = str((sv.payload or {}).get("name") or rel.from_id) if sv else str(rel.from_id)
                tname = str((tv.payload or {}).get("name") or rel.to_id) if tv else str(rel.to_id)
                stale_only_rel_keys.add((sname, str(rel.relation_type), tname))

        print(
            f"Graph ready: {len(all_docs)} chunks, {len(all_ents)} entities, "
            f"{len(all_rels)} relations, {len(shared_hub_ids)} shared cross-era hubs, "
            f"{len(stale_only_entity_names)} stale-only entities ({idx_total_s:.1f}s).",
            flush=True,
        )

        # Extract fixed query keywords ONCE per question so all 4 arms use identical keywords
        ledger.set_phase("keywords")

        async def _extract_kw(q: EvalQuestion) -> Tuple[List[str], List[str]]:
            async with api_sem:
                kw = await rag.extractor.extract_keywords(q.question)
                return (
                    list(kw.high_level_keywords or []),
                    list(kw.low_level_keywords or []),
                )

        fixed_kws: List[Tuple[List[str], List[str]]] = list(
            await asyncio.gather(*(_extract_kw(q) for q in QUESTIONS))
        )
        print(f"Extracted frozen dual-level keywords for all {len(QUESTIONS)} questions.", flush=True)

        async def eval_arm(
            arm_name: str,
            *,
            signal_channel: Optional[str] = None,
            min_signal: Optional[float] = None,
            signal_weight: Optional[float] = None,
            include_signals_in_context: bool = False,
            include_provenance: bool = False,
        ) -> List[Dict[str, Any]]:
            ledger.set_phase(arm_name)
            t_arm = time.perf_counter()

            async def run_one(
                q: EvalQuestion, hl: List[str], ll: List[str]
            ) -> Dict[str, Any]:
                qp = QueryParam(
                    mode=args.mode,
                    top_k=args.top_k,
                    max_total_tokens=None,
                    max_entity_tokens=None,
                    max_relation_tokens=None,
                    space=SPACE,
                    hl_keywords=hl,
                    ll_keywords=ll,
                    signal_channel=signal_channel,
                    signal_weight=signal_weight,
                    min_signal=min_signal,
                    include_signals_in_context=include_signals_in_context,
                    include_provenance=include_provenance,
                )
                async with api_sem:
                    qd = await rag.query_data(q.question, qp)
                    out = await rag.query(q.question, qp)

                data = qd["data"]
                chunks = data["chunks"]
                entities = data["entities"]
                relations = data["relationships"]

                stale_ch = sum(
                    1
                    for c in chunks
                    if ((c.get("metadata") or {}).get("doc_key") in STALE_DOC_KEYS)
                    or ((c.get("metadata") or {}).get("document") in STALE_FILENAMES)
                )
                cur_ch = sum(
                    1
                    for c in chunks
                    if ((c.get("metadata") or {}).get("doc_key") == CURRENT_DOC_KEY)
                    or ((c.get("metadata") or {}).get("document") == CURRENT_FILENAME)
                )
                ent_names = [str(e.get("entity_name") or "") for e in entities]
                shared_hits = sum(1 for en in ent_names if en in shared_hub_names)
                stale_ent_hits = sum(1 for en in ent_names if en in stale_only_entity_names)
                stale_rel_hits = sum(
                    1
                    for r in relations
                    if (
                        str(r.get("src_id") or ""),
                        str(r.get("relation_type") or ""),
                        str(r.get("tgt_id") or ""),
                    )
                    in stale_only_rel_keys
                )

                prov_ent_checked = 0
                prov_ent_ok = 0
                prov_rel_checked = 0
                prov_rel_ok = 0
                prov_anomalies: List[str] = []
                if include_provenance:
                    for e in entities:
                        prov_ent_checked += 1
                        sdks = list(e.get("source_doc_keys") or [])
                        if sdks == [CURRENT_DOC_KEY]:
                            prov_ent_ok += 1
                        else:
                            prov_anomalies.append(f"entity:{e.get('entity_name')}={sdks}")
                    for r in relations:
                        prov_rel_checked += 1
                        sdks = list(r.get("source_doc_keys") or [])
                        if sdks == [CURRENT_DOC_KEY]:
                            prov_rel_ok += 1
                        else:
                            prov_anomalies.append(
                                f"rel:({r.get('src_id')},{r.get('relation_type')},{r.get('tgt_id')})={sdks}"
                            )

                ans = str(out.get("answer", "")).strip()
                ok, votes, j_retries = await judge_answer_panel(judges, q, ans, judge_sem)
                return {
                    "id": q.qid,
                    "topic": q.topic,
                    "question": q.question,
                    "gold": q.gold,
                    "correct": ok,
                    "judge_votes": votes,
                    "judge_retries": j_retries,
                    "total_chunks_retrieved": len(chunks),
                    "stale_chunks_retrieved": stale_ch,
                    "current_chunks_retrieved": cur_ch,
                    "entities_retrieved": len(entities),
                    "relations_retrieved": len(relations),
                    "shared_hubs_retrieved": shared_hits,
                    "stale_only_entities_retrieved": stale_ent_hits,
                    "stale_only_relations_retrieved": stale_rel_hits,
                    "provenance_entities_checked": prov_ent_checked,
                    "provenance_entities_fy2024_only": prov_ent_ok,
                    "provenance_relations_checked": prov_rel_checked,
                    "provenance_relations_fy2024_only": prov_rel_ok,
                    "provenance_anomalies": prov_anomalies[:10],
                    "answer": ans[:1500],
                }

            rows = list(
                await asyncio.gather(
                    *(run_one(q, hl, ll) for q, (hl, ll) in zip(QUESTIONS, fixed_kws))
                )
            )
            dt_arm = time.perf_counter() - t_arm
            c_ok = sum(1 for r in rows if r["correct"])
            tot_c = sum(r["total_chunks_retrieved"] for r in rows)
            st_c = sum(r["stale_chunks_retrieved"] for r in rows)
            print(
                f"[{arm_name}] {c_ok}/{len(rows)} ({100.0 * c_ok / len(rows):.1f}%) | "
                f"stale_chunks={st_c}/{tot_c} ({100.0 * st_c / max(1, tot_c):.2f}%) | "
                f"avg_ents={sum(r['entities_retrieved'] for r in rows)/len(rows):.1f} | "
                f"avg_rels={sum(r['relations_retrieved'] for r in rows)/len(rows):.1f} | "
                f"shared_hubs/q={sum(r['shared_hubs_retrieved'] for r in rows)/len(rows):.2f} | "
                f"{dt_arm:.1f}s (live spend=${ledger.total_usd:.4f})",
                flush=True,
            )
            return rows

        # ------------------------------------------------------------------
        # Arm 1: Contaminated Baseline (`enable_signals=False`)
        # ------------------------------------------------------------------
        rag.config.enable_signals = False
        rag.config.use_signals_in_retrieval = False
        arm1_rows = await eval_arm("contaminated_baseline")

        # ------------------------------------------------------------------
        # Arm 2: Naive Retraction with Hub Bleed (`exclude_shared_hubs=False`)
        # ------------------------------------------------------------------
        rag.config.enable_signals = True
        trust_spec = SignalSpec(
            name=SIGNAL_CHANNEL,
            half_life_seconds=90.0 * 86400.0,
            squash="tanh",
            policy=build_rag_ripple_policy(
                kind="document",
                scope="space",
                max_hops=1,
                hop_decay=0.6,
            ),
            description="Source-level trust and retraction channel.",
        )
        rag.register_signal_spec(trust_spec)

        arm2_stale_receipts = 0
        for stale_dk in sorted(STALE_DOC_KEYS):
            recs = await rag.emit_source_signal(
                stale_dk,
                SIGNAL_CHANNEL,
                -1.0,
                spec=trust_spec,
                propagate=True,
                exclude_shared_hubs=False,
                space=SPACE,
            )
            arm2_stale_receipts += len(recs)
        await rag.emit_source_signal(
            CURRENT_DOC_KEY,
            SIGNAL_CHANNEL,
            1.0,
            spec=trust_spec,
            propagate=True,
            exclude_shared_hubs=False,
            space=SPACE,
        )

        arm2_hub_snapshot = await inspect_shared_hub_signals(
            rag, realm, SPACE, SIGNAL_CHANNEL, shared_hubs_meta
        )
        print(
            f"  [Arm 2 Hub Bleed] {arm2_hub_snapshot['dropped_below_min_signal_count']}/"
            f"{arm2_hub_snapshot['total_shared_hubs']} shared hubs driven below {MIN_SIGNAL} "
            f"(negative: {arm2_hub_snapshot['driven_negative_count']}). "
            f"Boeing hubs: {[(h['name'], h['signal_value'], h['dropped_by_min_signal']) for h in arm2_hub_snapshot['boeing_hubs'][:4]]}",
            flush=True,
        )

        arm2_rows = await eval_arm(
            "retracted_naive_hub_bleed",
            signal_channel=SIGNAL_CHANNEL,
            min_signal=MIN_SIGNAL,
            signal_weight=SIGNAL_WEIGHT,
            include_signals_in_context=False,
        )

        # ------------------------------------------------------------------
        # Clear Arm 2 signals -> Verify EXACT 0.000000 residual
        # ------------------------------------------------------------------
        for dk in sorted(STALE_DOC_KEYS | {CURRENT_DOC_KEY}):
            await rag.clear_source_signal(
                dk,
                SIGNAL_CHANNEL,
                spec=trust_spec,
                propagate=True,
                exclude_shared_hubs=False,
                space=SPACE,
            )
        arm2_clr_doc_res, arm2_clr_ent_res = await compute_signal_residuals(
            rag, realm, SPACE, SIGNAL_CHANNEL
        )
        print(
            f"  [Arm 2 -> Arm 3 clear_source_signal] max_doc_residual={arm2_clr_doc_res:.6f}, "
            f"max_entity_residual={arm2_clr_ent_res:.6f}",
            flush=True,
        )
        assert arm2_clr_doc_res < 1e-6, f"Non-zero doc residual after Arm 2 clear: {arm2_clr_doc_res}"
        assert arm2_clr_ent_res < 1e-6, f"Non-zero entity residual after Arm 2 clear: {arm2_clr_ent_res}"

        # ------------------------------------------------------------------
        # Arm 3: Hub-Safe Retraction (`exclude_shared_hubs=True`)
        # ------------------------------------------------------------------
        arm3_stale_receipts = 0
        for stale_dk in sorted(STALE_DOC_KEYS):
            recs = await rag.emit_source_signal(
                stale_dk,
                SIGNAL_CHANNEL,
                -1.0,
                spec=trust_spec,
                propagate=True,
                exclude_shared_hubs=True,
                space=SPACE,
            )
            arm3_stale_receipts += len(recs)
        await rag.emit_source_signal(
            CURRENT_DOC_KEY,
            SIGNAL_CHANNEL,
            1.0,
            spec=trust_spec,
            propagate=True,
            exclude_shared_hubs=True,
            space=SPACE,
        )

        arm3_hub_snapshot = await inspect_shared_hub_signals(
            rag, realm, SPACE, SIGNAL_CHANNEL, shared_hubs_meta
        )
        print(
            f"  [Arm 3 Hub-Safe] {arm3_hub_snapshot['dropped_below_min_signal_count']}/"
            f"{arm3_hub_snapshot['total_shared_hubs']} shared hubs dropped below {MIN_SIGNAL} "
            f"(neutral_zero: {arm3_hub_snapshot['neutral_zero_count']}). "
            f"Boeing hubs: {[(h['name'], h['signal_value'], h['dropped_by_min_signal']) for h in arm3_hub_snapshot['boeing_hubs'][:4]]}",
            flush=True,
        )
        assert arm3_hub_snapshot["dropped_below_min_signal_count"] == 0, (
            "Shared hubs should never drop below min_signal with exclude_shared_hubs=True!"
        )

        arm3_rows = await eval_arm(
            "retracted_hub_safe",
            signal_channel=SIGNAL_CHANNEL,
            min_signal=MIN_SIGNAL,
            signal_weight=SIGNAL_WEIGHT,
            include_signals_in_context=True,
        )

        # Non-destructive audit preservation check in Arm 3
        arm3_docs_now = await rag.store.client.get_vertices(
            "documents", realm, space=SPACE, include_embedding=False, include_signals=False
        )
        arm3_docs_preserved = len(arm3_docs_now)
        assert arm3_docs_preserved == len(all_docs), "Document rows changed during Arm 3!"

        # Clear Arm 3 signals -> Verify EXACT 0.000000 residual before Arm 4
        for dk in sorted(STALE_DOC_KEYS | {CURRENT_DOC_KEY}):
            await rag.clear_source_signal(
                dk,
                SIGNAL_CHANNEL,
                spec=trust_spec,
                propagate=True,
                exclude_shared_hubs=True,
                space=SPACE,
            )
        arm3_clr_doc_res, arm3_clr_ent_res = await compute_signal_residuals(
            rag, realm, SPACE, SIGNAL_CHANNEL
        )
        print(
            f"  [Arm 3 -> Arm 4 clear_source_signal] max_doc_residual={arm3_clr_doc_res:.6f}, "
            f"max_entity_residual={arm3_clr_ent_res:.6f}",
            flush=True,
        )
        assert arm3_clr_doc_res < 1e-6, f"Non-zero doc residual after Arm 3 clear: {arm3_clr_doc_res}"
        assert arm3_clr_ent_res < 1e-6, f"Non-zero entity residual after Arm 3 clear: {arm3_clr_ent_res}"

        # ------------------------------------------------------------------
        # Arm 4: Zero-DELETE Tombstone Frontier (`v1.27.0` `tombstone_document`)
        # ------------------------------------------------------------------
        rag.config.enable_signals = False
        rag.config.use_signals_in_retrieval = False
        tombstone_receipts: List[Dict[str, Any]] = []
        for stale_dk in sorted(STALE_DOC_KEYS):
            t0_tb = time.perf_counter()
            rec = await rag.tombstone_document(
                stale_dk, space=SPACE, reason=TOMBSTONE_REASON
            )
            tb_ms = (time.perf_counter() - t0_tb) * 1000.0
            tombstone_receipts.append({
                "doc_key": stale_dk,
                **rec,
                "latency_ms": round(tb_ms, 2),
            })
            print(
                f"  [Arm 4 Tombstone] {stale_dk}: chunks={rec['chunks']}, "
                f"mentions={rec['mentions']}, dormant={rec['dormant']}, "
                f"rel_withdrawn={rec['relations_withdrawn']}, "
                f"rel_orphaned={rec['relations_orphaned']} ({tb_ms:.1f} ms)",
                flush=True,
            )

        # Verify idempotency on repeat tombstone call
        idem_receipt = await rag.tombstone_document(
            sorted(STALE_DOC_KEYS)[0], space=SPACE, reason=TOMBSTONE_REASON
        )
        idem_ok = all(int(v) == 0 for v in idem_receipt.values())
        assert idem_ok, f"tombstone_document() not idempotent: {idem_receipt}"

        # Verify 100% non-destructive UPDATE-only document row preservation via post-graph reads
        arm4_docs_now = await rag.store.client.get_vertices(
            "documents", realm, space=SPACE, include_embedding=False, include_signals=False
        )
        assert len(arm4_docs_now) == len(all_docs), (
            f"Tombstone deleted document rows! Expected {len(all_docs)}, got {len(arm4_docs_now)}"
        )
        stale_marked_count = 0
        cur_live_count = 0
        for dv in arm4_docs_now:
            pl = dv.payload or {}
            dk = str(pl.get("doc_key") or "")
            if dk in STALE_DOC_KEYS:
                assert pl.get("tombstoned") is True, f"Stale chunk {dv.id} missing tombstoned=True"
                assert bool(pl.get("tombstoned_at")), f"Stale chunk {dv.id} missing tombstoned_at"
                assert pl.get("tombstone_reason") == TOMBSTONE_REASON
                stale_marked_count += 1
            elif dk == CURRENT_DOC_KEY:
                assert not pl.get("tombstoned"), f"Current FY2024 chunk {dv.id} was tombstoned!"
                cur_live_count += 1

        arm4_rows = await eval_arm(
            "tombstoned_zero_delete",
            include_provenance=True,
        )

        # Verify Arm 4 zero stale chunk leak & provenance accuracy
        arm4_stale_total = sum(r["stale_chunks_retrieved"] for r in arm4_rows)
        assert arm4_stale_total == 0, f"Arm 4 leaked {arm4_stale_total} stale chunks!"

        s1 = summarize_arm("contaminated_baseline", arm1_rows, None, judges=args.judges)
        s2 = summarize_arm("retracted_naive_hub_bleed", arm2_rows, arm1_rows, judges=args.judges)
        s3 = summarize_arm("retracted_hub_safe", arm3_rows, arm1_rows, judges=args.judges)
        s4 = summarize_arm(
            "tombstoned_zero_delete",
            arm4_rows,
            arm1_rows,
            judges=args.judges,
            verify_provenance=True,
        )

        wall_s = time.perf_counter() - t_wall_start
        pg_ver = importlib.metadata.version("post-graph")

        report: Dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "benchmark": (
                "Paper #2 Multi-Year SEC Boeing 10-K Source-Contamination, "
                "Hub-Bleed Protection, Retraction Recovery & Zero-DELETE Tombstone Frontier"
            ),
            "stack": {
                "post_graph": pg_ver,
                "post_graph_rag": PGR_VERSION,
                "database": "PostgreSQL 18 (pgvector, schema_per_realm=True)",
            },
            "models": {
                "extraction_and_synthesis": args.model,
                "auxiliary_keywords": args.aux_model,
                "embedding": args.embedding_model,
                "embedding_dim": args.embedding_dim,
                "judge_panel": list(args.judges),
            },
            "config": {
                "space": SPACE,
                "mode": args.mode,
                "top_k": args.top_k,
                "chunk_chars": args.chunk_chars,
                "gleaning_passes": args.gleaning_passes,
                "signal_channel": SIGNAL_CHANNEL,
                "min_signal": MIN_SIGNAL,
                "signal_weight": SIGNAL_WEIGHT,
                "token_cap": None,
                "reasoning_cap": None,
                "api_concurrency": args.api_concurrency,
                "judge_concurrency": args.judge_concurrency,
            },
            "wall_seconds": round(wall_s, 1),
            "cost_and_usage": ledger.snapshot(),
            "indexed_filings": indexed_filings,
            "graph_stats": {
                "total_chars": sum(f["chars"] for f in indexed_filings),
                "chunks": len(all_docs),
                "stale_chunks": stale_marked_count,
                "current_chunks": cur_live_count,
                "entities": len(all_ents),
                "relations": len(all_rels),
                "doc_mentions": len(all_mentions),
                "shared_cross_era_hubs": len(shared_hub_ids),
                "stale_only_entities": len(stale_only_entity_names),
                "stale_only_relations": len(stale_only_rel_keys),
                "index_seconds": round(idx_total_s, 1),
                "arm2_stale_signal_receipts": arm2_stale_receipts,
                "arm3_stale_signal_receipts": arm3_stale_receipts,
            },
            "hub_bleed_analysis": {
                "arm2_naive_hub_bleed": arm2_hub_snapshot,
                "arm3_hub_safe": arm3_hub_snapshot,
            },
            "governance_invariants": {
                "verbatim_gold_verified": True,
                "arm2_clear_max_doc_residual": round(arm2_clr_doc_res, 6),
                "arm2_clear_max_entity_residual": round(arm2_clr_ent_res, 6),
                "arm2_clear_exact_zero": (arm2_clr_doc_res < 1e-6 and arm2_clr_ent_res < 1e-6),
                "arm3_clear_max_doc_residual": round(arm3_clr_doc_res, 6),
                "arm3_clear_max_entity_residual": round(arm3_clr_ent_res, 6),
                "arm3_clear_exact_zero": (arm3_clr_doc_res < 1e-6 and arm3_clr_ent_res < 1e-6),
                "arm3_doc_rows_preserved": arm3_docs_preserved,
                "arm3_doc_rows_preserved_pct": round(100.0 * arm3_docs_preserved / max(1, len(all_docs)), 2),
                "arm4_doc_rows_preserved": len(arm4_docs_now),
                "arm4_doc_rows_preserved_pct": round(100.0 * len(arm4_docs_now) / max(1, len(all_docs)), 2),
                "arm4_stale_chunks_marked_tombstoned": stale_marked_count,
                "arm4_current_chunks_live": cur_live_count,
                "arm4_tombstone_audit_verified": (
                    len(arm4_docs_now) == len(all_docs)
                    and stale_marked_count + cur_live_count == len(all_docs)
                ),
                "arm4_tombstone_receipts": tombstone_receipts,
                "arm4_idempotency_receipt": idem_receipt,
                "arm4_idempotency_verified": idem_ok,
            },
            "arms": {
                "contaminated_baseline": {"summary": s1, "details": arm1_rows},
                "retracted_naive_hub_bleed": {"summary": s2, "details": arm2_rows},
                "retracted_hub_safe": {"summary": s3, "details": arm3_rows},
                "tombstoned_zero_delete": {"summary": s4, "details": arm4_rows},
            },
        }
    finally:
        try:
            await rag.store.client.drop_realm(realm, cascade=True)
            print(f"Dropped temporary realm '{realm}'.", flush=True)
        finally:
            await rag.close()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / args.out_json
    md_path = REPORTS_DIR / args.out_md
    json_str = json.dumps(report, indent=2)
    assert "\u2014" not in json_str, "Em dash detected in JSON report!"
    json_path.write_text(json_str, encoding="utf-8")
    md_path.write_text(build_markdown_report(report), encoding="utf-8")
    print(f"Wrote reports:\n  {json_path}\n  {md_path}", flush=True)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paper #2 Multi-Year SEC Boeing 10-K 4-Arm Retraction & Tombstone Eval"
    )
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--db-uri", default=DEFAULT_DB_URI)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--aux-model", default=DEFAULT_AUX_MODEL)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--embedding-dim", type=int, default=DEFAULT_EMBED_DIM)
    parser.add_argument("--judges", nargs="+", default=list(DEFAULT_JUDGES))
    parser.add_argument("--mode", default="mix")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--chunk-chars", type=int, default=2400)
    parser.add_argument("--gleaning-passes", type=int, default=1)
    parser.add_argument("--chunk-concurrency", type=int, default=6)
    parser.add_argument("--api-concurrency", type=int, default=12)
    parser.add_argument("--judge-concurrency", type=int, default=16)
    parser.add_argument("--out-json", default="paper2_boeing_retraction_gemini36.json")
    parser.add_argument("--out-md", default="paper2_boeing_retraction_gemini36.md")
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(run_eval(parse_args()))
