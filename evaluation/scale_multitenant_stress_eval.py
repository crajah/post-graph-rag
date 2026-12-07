"""Real Multi-Tenant Scale, Concurrency & Signal-Ripple Stress Benchmark.

100% local Ollama (`nomic-embed-text`, 768-d, $0.00 API cost) on PostgreSQL 18.
All database access goes strictly through `post-graph-rag` and `post-graph`
client APIs (zero raw SQL, zero direct Postgres access, zero cloud LLM calls).

Benchmarks against live PostgreSQL 18 using real multi-document passages from
`evaluation/sec_boeing/` and `evaluation/corpus/` across 2 realms and 3 spaces
per realm (6 isolated tenant partitions, 150 real chunks):
  1. Multi-tenant `realm` & `space` isolation under 24 concurrent async
     `query_data()` requests (`asyncio.gather`): asserts 0.0% cross-realm and
     0.0% cross-space leakage across chunks, entities, relations, and
     `include_provenance=True` doc keys.
  2. Top-k `pgvector` HNSW recall (`recall@5`, `recall@10`) and provenance
     accuracy across all 24 concurrent anchor queries.
  3. Signal ripple scale, multi-hop monotonic hop decay, strict cross-space /
     cross-realm isolation (0 leakage even on shared entity names), and exact
     retraction to 0.000000 max residual via `clear_entity_signal` and
     `clear_source_signal`.
"""

from __future__ import annotations

import asyncio
import json
import re
import statistics
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import post_graph
from post_graph import SignalSpec

import post_graph_rag
from post_graph_rag import (
    DocumentMetadata,
    Entity,
    ExtractionResult,
    GraphRAG,
    QueryParam,
    RAGConfig,
    Triple,
    build_rag_ripple_policy,
    paragraph_chunker,
)
from post_graph_rag.extractor import is_phrase_not_entity, is_pronominal

REPO_ROOT = Path(__file__).resolve().parent.parent
BOEING_DIR = REPO_ROOT / "evaluation" / "sec_boeing"
CORPUS_DIR = REPO_ROOT / "evaluation" / "corpus"
REPORTS_DIR = REPO_ROOT / "reports"

EMBED_MODEL = "nomic-embed-text"
EMBED_DIM = 768
LOCAL_MODEL = "qwen3-8b-nothink"
API_BASE = "http://localhost:11434/v1"
DB_URI = "postgresql://localhost:5432/postgres"

CHUNK_CHARS = 1200
OVERLAP_CHARS = 120


@dataclass(frozen=True)
class SourceSlice:
    realm_alias: str
    space: str
    filepath: Path
    doc_key: str
    doc_label: str
    category: str
    start_chunk: int
    end_chunk: int


@dataclass(frozen=True)
class AnchorQuery:
    query_id: str
    realm_alias: str
    space: str
    target_doc_key: str
    question: str
    hl_keywords: Tuple[str, ...]
    ll_keywords: Tuple[str, ...]


# 2 realms x 3 spaces = 6 isolated tenant partitions, 25 real chunks each = 150 real chunks.
SOURCE_SLICES: Tuple[SourceSlice, ...] = (
    # Realm 1, Space A: Legacy Boeing 10-K filings (FY2006 + FY2012)
    SourceSlice(
        realm_alias="r1",
        space="boeing_legacy",
        filepath=BOEING_DIR / "01_Boeing_10K_FY2006.txt",
        doc_key="r1/boeing_legacy/01_Boeing_10K_FY2006.txt",
        doc_label="Boeing FY2006 Form 10-K",
        category="sec_10k_fy2006",
        start_chunk=0,
        end_chunk=13,
    ),
    SourceSlice(
        realm_alias="r1",
        space="boeing_legacy",
        filepath=BOEING_DIR / "02_Boeing_10K_FY2012.txt",
        doc_key="r1/boeing_legacy/02_Boeing_10K_FY2012.txt",
        doc_label="Boeing FY2012 Form 10-K",
        category="sec_10k_fy2012",
        start_chunk=0,
        end_chunk=12,
    ),
    # Realm 1, Space B: Modern Boeing 10-K filings (FY2018 + FY2024)
    SourceSlice(
        realm_alias="r1",
        space="boeing_modern",
        filepath=BOEING_DIR / "03_Boeing_10K_FY2018.txt",
        doc_key="r1/boeing_modern/03_Boeing_10K_FY2018.txt",
        doc_label="Boeing FY2018 Form 10-K",
        category="sec_10k_fy2018",
        start_chunk=0,
        end_chunk=12,
    ),
    SourceSlice(
        realm_alias="r1",
        space="boeing_modern",
        filepath=BOEING_DIR / "05_Boeing_10K_FY2024.txt",
        doc_key="r1/boeing_modern/05_Boeing_10K_FY2024.txt",
        doc_label="Boeing FY2024 Form 10-K",
        category="sec_10k_fy2024",
        start_chunk=0,
        end_chunk=13,
    ),
    # Realm 1, Space C: Computing Pioneers (Ada Lovelace + Analytical Engine part 1)
    SourceSlice(
        realm_alias="r1",
        space="pioneers_lovelace",
        filepath=CORPUS_DIR / "Ada_Lovelace.txt",
        doc_key="r1/pioneers_lovelace/Ada_Lovelace.txt",
        doc_label="Ada Lovelace Biography",
        category="computing_history",
        start_chunk=0,
        end_chunk=16,
    ),
    SourceSlice(
        realm_alias="r1",
        space="pioneers_lovelace",
        filepath=CORPUS_DIR / "Analytical_engine.txt",
        doc_key="r1/pioneers_lovelace/Analytical_engine.txt",
        doc_label="Analytical Engine Technical Overview",
        category="computing_history",
        start_chunk=0,
        end_chunk=9,
    ),
    # Realm 2, Space A: Independent Boeing Audit (FY2020 + FY2024 part 2)
    SourceSlice(
        realm_alias="r2",
        space="boeing_pandemic",
        filepath=BOEING_DIR / "04_Boeing_10K_FY2020.txt",
        doc_key="r2/boeing_pandemic/04_Boeing_10K_FY2020.txt",
        doc_label="Boeing FY2020 Form 10-K",
        category="sec_10k_fy2020",
        start_chunk=0,
        end_chunk=15,
    ),
    SourceSlice(
        realm_alias="r2",
        space="boeing_pandemic",
        filepath=BOEING_DIR / "05_Boeing_10K_FY2024.txt",
        doc_key="r2/boeing_pandemic/05_Boeing_10K_FY2024_part2.txt",
        doc_label="Boeing FY2024 Form 10-K Programs",
        category="sec_10k_fy2024_programs",
        start_chunk=13,
        end_chunk=23,
    ),
    # Realm 2, Space B: Charles Babbage Biography
    SourceSlice(
        realm_alias="r2",
        space="pioneers_babbage",
        filepath=CORPUS_DIR / "Charles_Babbage.txt",
        doc_key="r2/pioneers_babbage/Charles_Babbage.txt",
        doc_label="Charles Babbage Biography",
        category="computing_history",
        start_chunk=0,
        end_chunk=25,
    ),
    # Realm 2, Space C: Difference Engine + Analytical Engine part 2
    SourceSlice(
        realm_alias="r2",
        space="pioneers_difference",
        filepath=CORPUS_DIR / "Difference_engine.txt",
        doc_key="r2/pioneers_difference/Difference_engine.txt",
        doc_label="Difference Engine Design History",
        category="computing_history",
        start_chunk=0,
        end_chunk=16,
    ),
    SourceSlice(
        realm_alias="r2",
        space="pioneers_difference",
        filepath=CORPUS_DIR / "Analytical_engine.txt",
        doc_key="r2/pioneers_difference/Analytical_engine_part2.txt",
        doc_label="Analytical Engine Legacy and Impact",
        category="computing_history",
        start_chunk=9,
        end_chunk=18,
    ),
)

# 24 real anchor queries (4 per tenant space across all 6 spaces) fired concurrently.
ANCHOR_QUERIES: Tuple[AnchorQuery, ...] = (
    # Realm 1 / boeing_legacy (4 queries)
    AnchorQuery(
        query_id="r1_legacy_q1",
        realm_alias="r1",
        space="boeing_legacy",
        target_doc_key="r1/boeing_legacy/01_Boeing_10K_FY2006.txt",
        question="How did Precision Engagement and Mobility Systems (PE&MS) and Network and Space Systems (N&SS) operate in 2006?",
        hl_keywords=("Integrated Defense Systems", "defense segments", "2006"),
        ll_keywords=("Precision Engagement and Mobility Systems", "Network and Space Systems", "Support Systems"),
    ),
    AnchorQuery(
        query_id="r1_legacy_q2",
        realm_alias="r1",
        space="boeing_legacy",
        target_doc_key="r1/boeing_legacy/01_Boeing_10K_FY2006.txt",
        question="What drove 737NG, 747, and 787 backlog orders in excess of deliveries and accounting quantity estimates in 2006?",
        hl_keywords=("commercial aircraft backlog", "accounting quantity", "2006"),
        ll_keywords=("737NG", "747", "787", "Commercial Airplanes"),
    ),
    AnchorQuery(
        query_id="r1_legacy_q3",
        realm_alias="r1",
        space="boeing_legacy",
        target_doc_key="r1/boeing_legacy/02_Boeing_10K_FY2012.txt",
        question="What were Boeing's effective income tax rates in 2012, 2011, and 2010 and satellite litigation judgment details?",
        hl_keywords=("effective income tax rates", "satellite litigation", "2012"),
        ll_keywords=("Boeing", "income tax", "charitable contribution"),
    ),
    AnchorQuery(
        query_id="r1_legacy_q4",
        realm_alias="r1",
        space="boeing_legacy",
        target_doc_key="r1/boeing_legacy/02_Boeing_10K_FY2012.txt",
        question="How did U.S. dollar airplane sales and fluctuating foreign exchange rates affect competitors in 2012?",
        hl_keywords=("foreign exchange rates", "freighter aircraft", "2012"),
        ll_keywords=("Commercial Airplanes", "U.S. dollars", "Boeing"),
    ),
    # Realm 1 / boeing_modern (4 queries)
    AnchorQuery(
        query_id="r1_modern_q1",
        realm_alias="r1",
        space="boeing_modern",
        target_doc_key="r1/boeing_modern/03_Boeing_10K_FY2018.txt",
        question="What reach-forward losses did Boeing record on the KC-46A Tanker program and T-X Trainer and MQ-25 competitions in 2018?",
        hl_keywords=("KC-46A Tanker", "reach-forward losses", "2018"),
        ll_keywords=("KC-46A Tanker", "T-X Trainer", "MQ-25"),
    ),
    AnchorQuery(
        query_id="r1_modern_q2",
        realm_alias="r1",
        space="boeing_modern",
        target_doc_key="r1/boeing_modern/03_Boeing_10K_FY2018.txt",
        question="How did EMD contract and LRIP aircraft reach-forward losses evolve across 2016, 2017, and 2018?",
        hl_keywords=("EMD contract", "LRIP aircraft", "reach-forward losses"),
        ll_keywords=("KC-46A Tanker", "LRIP", "EMD"),
    ),
    AnchorQuery(
        query_id="r1_modern_q3",
        realm_alias="r1",
        space="boeing_modern",
        target_doc_key="r1/boeing_modern/05_Boeing_10K_FY2024.txt",
        question="What was the 2024 net loss attributable to Boeing shareholders and loss from operations compared with 2023?",
        hl_keywords=("net loss attributable", "loss from operations", "2024"),
        ll_keywords=("Boeing", "Commercial Airplanes", "Defense, Space & Security"),
    ),
    AnchorQuery(
        query_id="r1_modern_q4",
        realm_alias="r1",
        space="boeing_modern",
        target_doc_key="r1/boeing_modern/05_Boeing_10K_FY2024.txt",
        question="How much did BCA revenues decrease in 2024 and what was Commercial Airplanes operating margin?",
        hl_keywords=("BCA revenues", "operating margins", "2024"),
        ll_keywords=("Commercial Airplanes", "BCA", "Boeing"),
    ),
    # Realm 1 / pioneers_lovelace (4 queries)
    AnchorQuery(
        query_id="r1_lovelace_q1",
        realm_alias="r1",
        space="pioneers_lovelace",
        target_doc_key="r1/pioneers_lovelace/Ada_Lovelace.txt",
        question="Who was Augusta Ada King, Countess of Lovelace, and what was her connection to Lord Byron?",
        hl_keywords=("Ada Lovelace biography", "Lord Byron", "separation"),
        ll_keywords=("Ada Lovelace", "Lord Byron", "Charles Babbage"),
    ),
    AnchorQuery(
        query_id="r1_lovelace_q2",
        realm_alias="r1",
        space="pioneers_lovelace",
        target_doc_key="r1/pioneers_lovelace/Ada_Lovelace.txt",
        question="What did Ada Lovelace write to Augustus De Morgan while studying differential calculus?",
        hl_keywords=("differential calculus", "correspondence", "mathematics"),
        ll_keywords=("Ada Lovelace", "Augustus De Morgan"),
    ),
    AnchorQuery(
        query_id="r1_lovelace_q3",
        realm_alias="r1",
        space="pioneers_lovelace",
        target_doc_key="r1/pioneers_lovelace/Analytical_engine.txt",
        question="When was the analytical engine first described by Charles Babbage as a digital mechanical general-purpose computer?",
        hl_keywords=("analytical engine design", "general-purpose computer", "1837"),
        ll_keywords=("Analytical Engine", "Charles Babbage", "Difference Engine"),
    ),
    AnchorQuery(
        query_id="r1_lovelace_q4",
        realm_alias="r1",
        space="pioneers_lovelace",
        target_doc_key="r1/pioneers_lovelace/Analytical_engine.txt",
        question="How did the British Association for the Advancement of Science describe the analytical engine in 1878?",
        hl_keywords=("British Association", "mechanical computer", "1878"),
        ll_keywords=("Analytical Engine", "British Association for the Advancement of Science"),
    ),
    # Realm 2 / boeing_pandemic (4 queries)
    AnchorQuery(
        query_id="r2_pandemic_q1",
        realm_alias="r2",
        space="boeing_pandemic",
        target_doc_key="r2/boeing_pandemic/04_Boeing_10K_FY2020.txt",
        question="How did the 737 MAX grounding and COVID-19 pandemic affect core operating loss in 2020 compared with 2019?",
        hl_keywords=("COVID-19 pandemic", "core operating loss", "2020"),
        ll_keywords=("737 MAX", "COVID-19", "Boeing"),
    ),
    AnchorQuery(
        query_id="r2_pandemic_q2",
        realm_alias="r2",
        space="boeing_pandemic",
        target_doc_key="r2/boeing_pandemic/04_Boeing_10K_FY2020.txt",
        question="How much did BCA revenues decrease in 2020 and what was cost of sales as a percentage of revenues?",
        hl_keywords=("cost of sales", "research and development", "2020"),
        ll_keywords=("Commercial Airplanes", "BCA", "Boeing"),
    ),
    AnchorQuery(
        query_id="r2_pandemic_q3",
        realm_alias="r2",
        space="boeing_pandemic",
        target_doc_key="r2/boeing_pandemic/05_Boeing_10K_FY2024_part2.txt",
        question="What did the FAA investigation in February 2024 find about Boeing and Spirit manufacturing quality control on 737-9?",
        hl_keywords=("FAA investigation", "manufacturing quality", "737-9"),
        ll_keywords=("FAA", "737-9", "Spirit AeroSystems", "Boeing"),
    ),
    AnchorQuery(
        query_id="r2_pandemic_q4",
        realm_alias="r2",
        space="boeing_pandemic",
        target_doc_key="r2/boeing_pandemic/05_Boeing_10K_FY2024_part2.txt",
        question="How does Boeing Fleet Support assist commercial aircraft operators and what equity method investments affected BDS?",
        hl_keywords=("Fleet Support", "equity method investments", "BDS"),
        ll_keywords=("Boeing", "Defense, Space & Security", "Commercial Airplanes"),
    ),
    # Realm 2 / pioneers_babbage (4 queries)
    AnchorQuery(
        query_id="r2_babbage_q1",
        realm_alias="r2",
        space="pioneers_babbage",
        target_doc_key="r2/pioneers_babbage/Charles_Babbage.txt",
        question="When was Charles Babbage born and why is he considered a father of the computer?",
        hl_keywords=("Charles Babbage biography", "programmable computer", "polymath"),
        ll_keywords=("Charles Babbage", "Analytical Engine"),
    ),
    AnchorQuery(
        query_id="r2_babbage_q2",
        realm_alias="r2",
        space="pioneers_babbage",
        target_doc_key="r2/pioneers_babbage/Charles_Babbage.txt",
        question="What role did Charles Babbage play in founding the Royal Astronomical Society in 1820 and his Cambridge professorship?",
        hl_keywords=("Royal Astronomical Society", "Cambridge professorship", "1820"),
        ll_keywords=("Charles Babbage", "Royal Astronomical Society", "Cambridge University"),
    ),
    AnchorQuery(
        query_id="r2_babbage_q3",
        realm_alias="r2",
        space="pioneers_babbage",
        target_doc_key="r2/pioneers_babbage/Charles_Babbage.txt",
        question="How did Babbage's book Decline lead to the formation of the British Association for the Advancement of Science in 1831?",
        hl_keywords=("Declinarians", "British Association for the Advancement of Science", "1831"),
        ll_keywords=("Charles Babbage", "British Association for the Advancement of Science"),
    ),
    AnchorQuery(
        query_id="r2_babbage_q4",
        realm_alias="r2",
        space="pioneers_babbage",
        target_doc_key="r2/pioneers_babbage/Charles_Babbage.txt",
        question="What natural theology ideas and correspondence with John Herschel did Babbage include in his Ninth Bridgewater Treatise?",
        hl_keywords=("natural theology", "natural law", "correspondence"),
        ll_keywords=("Charles Babbage", "John Herschel"),
    ),
    # Realm 2 / pioneers_difference (4 queries)
    AnchorQuery(
        query_id="r2_diff_q1",
        realm_alias="r2",
        space="pioneers_difference",
        target_doc_key="r2/pioneers_difference/Difference_engine.txt",
        question="How does a difference engine tabulate polynomial functions using the method of finite differences?",
        hl_keywords=("polynomial functions", "method of finite differences", "mechanical calculator"),
        ll_keywords=("Difference Engine", "Charles Babbage"),
    ),
    AnchorQuery(
        query_id="r2_diff_q2",
        realm_alias="r2",
        space="pioneers_difference",
        target_doc_key="r2/pioneers_difference/Difference_engine.txt",
        question="Where was the completed difference engine displayed after being transferred to Intellectual Ventures in Seattle?",
        hl_keywords=("Intellectual Ventures", "Seattle display", "decimal columns"),
        ll_keywords=("Difference Engine", "Intellectual Ventures", "Seattle"),
    ),
    AnchorQuery(
        query_id="r2_diff_q3",
        realm_alias="r2",
        space="pioneers_difference",
        target_doc_key="r2/pioneers_difference/Analytical_engine_part2.txt",
        question="How did Henry Babbage continue his father's work on the analytical engine from 1872 onward?",
        hl_keywords=("Henry Babbage", "analytical engine continuation", "1872"),
        ll_keywords=("Henry Babbage", "Analytical Engine", "Charles Babbage"),
    ),
    AnchorQuery(
        query_id="r2_diff_q4",
        realm_alias="r2",
        space="pioneers_difference",
        target_doc_key="r2/pioneers_difference/Analytical_engine_part2.txt",
        question="How does the analytical engine compare to ENIAC as a programmable and Turing-complete machine?",
        hl_keywords=("ENIAC", "Turing-complete", "programmable computer"),
        ll_keywords=("Analytical Engine", "ENIAC", "Charles Babbage"),
    ),
)


# Real domain entity patterns verified verbatim against chunk text.
# Each entry: (canonical_name, entity_type, compiled_regex, short_description)
DOMAIN_ENTITY_PATTERNS: Tuple[Tuple[str, str, re.Pattern[str], str], ...] = (
    ("Boeing", "Organization", re.compile(r"\bBoeing\b"), "The Boeing Company aerospace and defense manufacturer."),
    ("Commercial Airplanes", "Segment", re.compile(r"\bCommercial Airplanes\b|\bBCA\b"), "Boeing Commercial Airplanes business segment."),
    ("Defense, Space & Security", "Segment", re.compile(r"\bDefense,\s*Space\s*&\s*Security\b|\bBDS\b"), "Boeing Defense, Space & Security segment."),
    ("Integrated Defense Systems", "Segment", re.compile(r"\bIntegrated Defense Systems\b|\bIDS\b"), "Boeing Integrated Defense Systems legacy segment."),
    ("Global Services", "Segment", re.compile(r"\bGlobal Services\b|\bBGS\b"), "Boeing Global Services aftermarket support segment."),
    ("Boeing Capital Corporation", "Segment", re.compile(r"\bBoeing Capital\b|\bBCC\b"), "Boeing Capital aircraft financing subsidiary."),
    ("Precision Engagement and Mobility Systems", "Segment", re.compile(r"\bPrecision Engagement and Mobility Systems\b|\bPE&MS\b"), "IDS Precision Engagement and Mobility Systems unit."),
    ("Network and Space Systems", "Segment", re.compile(r"\bNetwork and Space Systems\b|\bN&SS\b"), "IDS Network and Space Systems unit."),
    ("Support Systems", "Segment", re.compile(r"\bSupport Systems\b"), "Defense Support Systems business unit."),
    ("737 Program", "Aircraft", re.compile(r"\b737(?:NG|-\d+)?\b"), "Boeing 737 narrow-body commercial jetliner family."),
    ("737 MAX", "Aircraft", re.compile(r"\b737\s*MAX\b"), "Boeing 737 MAX commercial aircraft family."),
    ("737-9", "Aircraft", re.compile(r"\b737-9\b"), "Boeing 737-9 commercial jetliner variant."),
    ("747 Program", "Aircraft", re.compile(r"\b747(?:-\d+)?\b"), "Boeing 747 wide-body commercial aircraft program."),
    ("767 Program", "Aircraft", re.compile(r"\b767(?:-\d+)?\b"), "Boeing 767 wide-body aircraft and tanker base program."),
    ("777 Program", "Aircraft", re.compile(r"\b777(?:X|-\d+)?\b"), "Boeing 777 wide-body commercial aircraft program."),
    ("787 Dreamliner", "Aircraft", re.compile(r"\b787(?:-\d+)?\b"), "Boeing 787 Dreamliner composite wide-body aircraft."),
    ("KC-46A Tanker", "Program", re.compile(r"\bKC-46A?\b"), "KC-46A aerial refueling tanker defense program."),
    ("T-X Trainer", "Program", re.compile(r"\bT-X\b|\bT-7A\b"), "Military jet trainer aircraft competition and program."),
    ("MQ-25", "Program", re.compile(r"\bMQ-25\b"), "MQ-25 unmanned carrier-based aerial refueling program."),
    ("C-17 Globemaster", "Program", re.compile(r"\bC-17\b"), "C-17 military transport aircraft program."),
    ("F/A-18 Program", "Program", re.compile(r"\bF/A-18\b|\bF-15\b"), "Military tactical fighter aircraft program."),
    ("FAA", "Regulator", re.compile(r"\bFAA\b|Federal Aviation Administration"), "U.S. Federal Aviation Administration aviation regulator."),
    ("NASA", "Organization", re.compile(r"\bNASA\b"), "National Aeronautics and Space Administration."),
    ("U.S. Department of Defense", "Organization", re.compile(r"\bDepartment of Defense\b|\bDoD\b|\bU\.S\. Air Force\b|\bU\.S\. Navy\b"), "United States defense customer and military branches."),
    ("Spirit AeroSystems", "Organization", re.compile(r"\bSpirit(?:\s+AeroSystems)?\b"), "Aerostructures supplier Spirit AeroSystems."),
    ("Alaska Airlines", "Organization", re.compile(r"\bAlaska Airlines\b"), "Commercial airline operator Alaska Airlines."),
    ("IATA", "Organization", re.compile(r"\bIATA\b"), "International Air Transport Association."),
    ("IAM 751", "Organization", re.compile(r"\bIAM\s*751\b|\bwork stoppage\b"), "IAM District 751 machinists union and labor stoppage."),
    ("Airbus", "Organization", re.compile(r"\bAirbus\b"), "European commercial aerospace competitor Airbus."),
    ("COVID-19", "Event", re.compile(r"\bCOVID-19\b|\bpandemic\b"), "COVID-19 global pandemic disrupting commercial aviation."),
    ("Rocketdyne", "Organization", re.compile(r"\bRocketdyne\b"), "Rocket propulsion business divested by Boeing."),
    ("Fleet Support", "Concept", re.compile(r"\bFleet Support\b"), "Commercial aircraft operator fleet support services."),
    ("Program Accounting", "Concept", re.compile(r"\baccounting quantity\b|\breach-forward\b"), "Aerospace program accounting quantities and reach-forward loss rules."),
    ("Contractual Backlog", "Concept", re.compile(r"\bbacklog\b", re.IGNORECASE), "Unfilled firm commercial and defense contract backlog."),
    ("Pension Plan", "Concept", re.compile(r"\bpension\b|\bFAS/CAS\b", re.IGNORECASE), "Defined benefit pension costs and FAS/CAS adjustments."),
    ("Ada Lovelace", "Person", re.compile(r"\bAda Lovelace\b|\bCountess of Lovelace\b|\bLovelace\b"), "English mathematician Augusta Ada King, Countess of Lovelace."),
    ("Charles Babbage", "Person", re.compile(r"\bCharles Babbage\b|\bBabbage\b"), "English mathematician and inventor Charles Babbage."),
    ("Analytical Engine", "Machine", re.compile(r"\banalytical engine\b", re.IGNORECASE), "Proposed mechanical general-purpose programmable computer."),
    ("Difference Engine", "Machine", re.compile(r"\bdifference engine\b", re.IGNORECASE), "Automatic mechanical calculator tabulating polynomial functions."),
    ("Lord Byron", "Person", re.compile(r"\bLord Byron\b|\bByron\b"), "English poet George Gordon Byron, father of Ada Lovelace."),
    ("Anne Isabella Milbanke", "Person", re.compile(r"\bAnnabella\b|\bMilbanke\b|\bLady Byron\b"), "Anne Isabella Milbanke, Lady Byron, mother of Ada Lovelace."),
    ("Augustus De Morgan", "Person", re.compile(r"\bDe Morgan\b"), "Mathematician Augustus De Morgan, tutor to Ada Lovelace."),
    ("Mary Somerville", "Person", re.compile(r"\bMary Somerville\b|\bSomerville\b"), "Scottish mathematician and scientist Mary Somerville."),
    ("Luigi Menabrea", "Person", re.compile(r"\bMenabrea\b"), "Italian engineer Luigi Federico Menabrea."),
    ("William King", "Person", re.compile(r"\bWilliam King\b|\bEarl of Lovelace\b"), "William King-Noel, 1st Earl of Lovelace."),
    ("John Herschel", "Person", re.compile(r"\bHerschel\b"), "English astronomer and mathematician John Herschel."),
    ("George Peacock", "Person", re.compile(r"\bPeacock\b"), "Mathematician George Peacock of Cambridge."),
    ("Michael Faraday", "Person", re.compile(r"\bFaraday\b"), "English scientist Michael Faraday."),
    ("Charles Dickens", "Person", re.compile(r"\bDickens\b"), "English author Charles Dickens."),
    ("Charles Wheatstone", "Person", re.compile(r"\bWheatstone\b"), "English physicist and inventor Charles Wheatstone."),
    ("Joseph Clement", "Person", re.compile(r"\bClement\b"), "Master toolmaker Joseph Clement."),
    ("Per Georg Scheutz", "Person", re.compile(r"\bScheutz\b"), "Swedish inventor Per Georg Scheutz."),
    ("Henry Babbage", "Person", re.compile(r"\bHenry(?:\s+Prevost)?\s+Babbage\b|\bHenry\b"), "Henry Prevost Babbage, son of Charles Babbage."),
    ("Alan Turing", "Person", re.compile(r"\bTuring\b"), "Mathematician Alan Turing and Turing-completeness."),
    ("Howard Aiken", "Person", re.compile(r"\bAiken\b"), "Computer pioneer Howard Aiken."),
    ("ENIAC", "Machine", re.compile(r"\bENIAC\b"), "Early electronic general-purpose digital computer ENIAC."),
    ("Jacquard Loom", "Machine", re.compile(r"\bJacquard\b"), "Punched-card Jacquard mechanical loom."),
    ("Punched Cards", "Concept", re.compile(r"\bpunched cards?\b|\bpunch cards?\b", re.IGNORECASE), "Punched-card input and control mechanism."),
    ("Bernoulli Numbers", "Concept", re.compile(r"\bBernoulli\b"), "Sequence of Bernoulli numbers computed by Ada Lovelace's algorithm."),
    ("Method of Finite Differences", "Concept", re.compile(r"\bfinite differences\b|\bpolynomial functions\b", re.IGNORECASE), "Mathematical method of finite differences for polynomial tables."),
    ("Royal Society", "Institution", re.compile(r"\bRoyal Society\b"), "The Royal Society of London."),
    ("Royal Astronomical Society", "Institution", re.compile(r"\b(?:Royal\s+)?Astronomical Society\b"), "Royal Astronomical Society founded in 1820."),
    ("Royal Institution", "Institution", re.compile(r"\bRoyal Institution\b"), "The Royal Institution of Great Britain."),
    ("British Association for the Advancement of Science", "Institution", re.compile(r"\bBritish Association for the Advancement of Science\b|\bBAAS\b"), "British Association for the Advancement of Science."),
    ("Cambridge University", "Institution", re.compile(r"\bCambridge\b|\bTrinity College\b|\bPeterhouse\b"), "University of Cambridge and its constituent colleges."),
    ("Science Museum", "Institution", re.compile(r"\bScience Museum\b"), "Science Museum in London housing Babbage reconstructions."),
    ("Intellectual Ventures", "Institution", re.compile(r"\bIntellectual Ventures\b"), "Intellectual Ventures in Seattle displaying Difference Engine No. 2."),
    ("Seattle", "Location", re.compile(r"\bSeattle\b"), "Seattle, Washington."),
    ("London", "Location", re.compile(r"\bLondon\b"), "London, United Kingdom."),
)

# Secondary regex for multi-word capitalized proper noun phrases grounded in real text
PROPER_NOUN_RE = re.compile(
    r"(?<=[a-z,;]\s)([A-Z][a-z]{2,}(?:\s+(?:of|and|for|the)?\s*[A-Z][a-z]{2,}){1,2})\b"
)

STOP_PROPER_PHRASES: Set[str] = {
    "Item",
    "Table",
    "Note",
    "Notes",
    "December",
    "January",
    "February",
    "March",
    "April",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "United States",
    "New York",
    "North America",
    "Management Discussion",
    "Financial Condition",
    "Results of Operations",
    "Consolidated Statements",
    "Operating Earnings",
    "Cash Flows",
    "Net Loss",
    "Core Operating",
    "Total Revenues",
    "Cost of Sales",
    "Income Tax",
    "Research and Development",
    "Commercial Aircraft",
    "Defense Systems",
    "The Following",
    "During The",
    "In Addition",
    "For Example",
    "As Previously",
}


def _choose_predicate(src_type: str, dst_type: str) -> str:
    """Return a specific, non-vague relation predicate based on entity types."""
    pair = (src_type, dst_type)
    mapping = {
        ("Filing", "Organization"): "REPORTS_FOR",
        ("Filing", "Segment"): "COVERS_SEGMENT",
        ("Filing", "Aircraft"): "DISCLOSES_AIRCRAFT",
        ("Filing", "Program"): "DISCLOSES_PROGRAM",
        ("Filing", "Concept"): "DOCUMENTS_METRIC",
        ("Document", "Person"): "PROFILES_PERSON",
        ("Document", "Machine"): "DESCRIBES_MACHINE",
        ("Document", "Institution"): "CITES_INSTITUTION",
        ("Organization", "Segment"): "OPERATES_SEGMENT",
        ("Organization", "Aircraft"): "MANUFACTURES_AIRCRAFT",
        ("Organization", "Program"): "EXECUTES_PROGRAM",
        ("Organization", "Regulator"): "REGULATED_BY",
        ("Organization", "Event"): "IMPACTED_BY_EVENT",
        ("Segment", "Aircraft"): "PRODUCES_AIRCRAFT",
        ("Segment", "Program"): "MANAGES_PROGRAM",
        ("Segment", "Concept"): "TRACKS_METRIC",
        ("Aircraft", "Regulator"): "CERTIFIED_BY",
        ("Aircraft", "Event"): "DISRUPTED_BY",
        ("Aircraft", "Concept"): "ACCOUNTED_UNDER",
        ("Person", "Machine"): "DEVELOPED_MACHINE",
        ("Person", "Person"): "CORRESPONDED_WITH",
        ("Person", "Institution"): "AFFILIATED_WITH",
        ("Person", "Concept"): "CONTRIBUTED_TO_CONCEPT",
        ("Person", "Location"): "RESIDED_IN",
        ("Machine", "Concept"): "IMPLEMENTS_CONCEPT",
        ("Machine", "Institution"): "EXHIBITED_AT",
        ("Machine", "Machine"): "PRECEDED_OR_INSPIRED",
        ("Institution", "Location"): "LOCATED_IN",
    }
    return mapping.get(pair, "CONTEXTUALLY_LINKED_TO")


def extract_deterministic(chunk_text: str, doc_label: str, is_filing: bool) -> ExtractionResult:
    """Deterministically extract real entities and multi-hop chain triples from chunk text."""
    hits: List[Tuple[int, str, str, str]] = []
    seen_lower: Set[str] = set()

    for name, etype, pattern, desc in DOMAIN_ENTITY_PATTERNS:
        m = pattern.search(chunk_text)
        if m is not None and name.lower() not in seen_lower:
            seen_lower.add(name.lower())
            hits.append((m.start(), name, etype, desc))

    # Extract additional verbatim proper noun phrases directly from the real passage
    for m in PROPER_NOUN_RE.finditer(chunk_text):
        phrase = " ".join(m.group(1).split())
        if len(phrase) < 6 or len(phrase) > 55:
            continue
        if phrase in STOP_PROPER_PHRASES or phrase.lower() in seen_lower:
            continue
        if is_pronominal(phrase) or is_phrase_not_entity(phrase, True):
            continue
        # Skip phrases starting with common months/stopwords
        first_word = phrase.split()[0]
        if first_word in STOP_PROPER_PHRASES or first_word in {"The", "This", "That", "These", "Those", "When", "Where", "While", "After", "Before", "During", "Although", "However", "Moreover", "Because"}:
            continue
        seen_lower.add(phrase.lower())
        hits.append((m.start(), phrase, "Entity", f"Named reference extracted from {doc_label}."))

    # Order by verbatim position in the passage and cap to keep graph crisp and fast
    hits.sort(key=lambda item: item[0])
    hits = hits[:7]

    doc_type = "Filing" if is_filing else "Document"
    entities: List[Entity] = [
        Entity(
            name=doc_label,
            type=doc_type,
            description=f"Source document {doc_label}.",
        )
    ]
    for _, name, etype, desc in hits:
        if name.lower() != doc_label.lower():
            entities.append(Entity(name=name, type=etype, description=desc))

    triples: List[Triple] = []
    # Link entities in passage order (chain topology -> natural multi-hop paths!)
    if len(entities) >= 2:
        # Connect document anchor to the first two extracted entities
        first = entities[1]
        triples.append(
            Triple(
                subject=doc_label,
                predicate=_choose_predicate(doc_type, first.type),
                object=first.name,
                description=f"{doc_label} discusses {first.name}.",
                confidence=1.0,
            )
        )
        for idx in range(1, len(entities) - 1):
            src = entities[idx]
            dst = entities[idx + 1]
            triples.append(
                Triple(
                    subject=src.name,
                    predicate=_choose_predicate(src.type, dst.type),
                    object=dst.name,
                    description=f"Passage in {doc_label} links {src.name} with {dst.name}.",
                    confidence=0.95,
                )
            )

    return ExtractionResult(entities=entities, triples=triples)


def build_rag(realm: str) -> GraphRAG:
    cfg = RAGConfig(
        api_base=API_BASE,
        api_key="ollama",
        model=LOCAL_MODEL,
        embedding_model=EMBED_MODEL,
        embedding_dim=EMBED_DIM,
        embedding_batch_size=64,
        db_uri=DB_URI,
        realm=realm,
        schema_per_realm=True,
        pool_min_size=4,
        pool_max_size=16,
        gleaning_passes=0,
        max_concurrent_chunks=1,
        chunk_chars=CHUNK_CHARS,
        embed_relations=True,
        merge_strategy="rrf",
        max_hops=2,
        enable_signals=True,
        use_signals_in_retrieval=False,
        auto_reinforce_salience=False,
        record_retrieval_events=False,
        signal_scope="space",
        include_provenance=True,
    )
    return GraphRAG(cfg)


def compute_bfs_hops(
    origin_id: str, edges: Sequence[Any], max_depth: int = 4
) -> Dict[str, int]:
    """Compute exact undirected BFS shortest-path hops from origin_id over edges."""
    adj: Dict[str, Set[str]] = {}
    for e in edges:
        u = str(e.from_id)
        v = str(e.to_id)
        if u == v:
            continue
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)

    dist: Dict[str, int] = {str(origin_id): 0}
    q: deque[str] = deque([str(origin_id)])
    while q:
        cur = q.popleft()
        d = dist[cur]
        if d >= max_depth:
            continue
        for nxt in adj.get(cur, ()):
            if nxt not in dist:
                dist[nxt] = d + 1
                q.append(nxt)
    return dist


async def run_benchmark() -> Dict[str, Any]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    realm_names = {
        "r1": f"eval_stress_r1_{run_id}",
        "r2": f"eval_stress_r2_{run_id}",
    }
    spaces_by_realm: Dict[str, Tuple[str, ...]] = {
        "r1": ("boeing_legacy", "boeing_modern", "pioneers_lovelace"),
        "r2": ("boeing_pandemic", "pioneers_babbage", "pioneers_difference"),
    }

    rags: Dict[str, GraphRAG] = {
        alias: build_rag(rname) for alias, rname in realm_names.items()
    }
    for rag in rags.values():
        await rag.initialize()

    print(
        f"=== Multi-Tenant Scale, Concurrency & Signal-Ripple Stress Benchmark ===\n"
        f"Realms: r1={realm_names['r1']}, r2={realm_names['r2']}\n"
        f"Embeddings: local Ollama {EMBED_MODEL} ({EMBED_DIM}-d) at {API_BASE} ($0.00 cost)"
    )

    try:
        # ------------------------------------------------------------------
        # Stage 1: Index 150 real chunks across 2 realms x 3 spaces
        # ------------------------------------------------------------------
        t_index_start = time.perf_counter()
        indexed_chunks_count = 0
        expected_doc_keys: Dict[Tuple[str, str], Set[str]] = {}
        chunk_cache: Dict[Path, List[str]] = {}

        for sl in SOURCE_SLICES:
            if sl.filepath not in chunk_cache:
                raw_text = sl.filepath.read_text(encoding="utf-8")
                chunk_cache[sl.filepath] = paragraph_chunker(
                    raw_text,
                    chunk_chars=CHUNK_CHARS,
                    overlap_chars=OVERLAP_CHARS,
                )
            chunks = chunk_cache[sl.filepath][sl.start_chunk : sl.end_chunk]
            assert len(chunks) == (sl.end_chunk - sl.start_chunk), (
                f"Expected {sl.end_chunk - sl.start_chunk} chunks from {sl.filepath}, got {len(chunks)}"
            )
            rag = rags[sl.realm_alias]
            is_filing = sl.filepath.parent == BOEING_DIR
            expected_doc_keys.setdefault((sl.realm_alias, sl.space), set()).add(sl.doc_key)

            for offset, chunk_text in enumerate(chunks):
                ext = extract_deterministic(chunk_text, sl.doc_label, is_filing=is_filing)
                meta = DocumentMetadata(
                    source=f"{sl.realm_alias}/{sl.space}/{sl.filepath.name}",
                    document=sl.filepath.name,
                    category=sl.category,
                    space=sl.space,
                    doc_key=sl.doc_key,
                    paragraph=sl.start_chunk + offset,
                )
                await rag.index_document(
                    chunk_text,
                    metadata=meta,
                    space=sl.space,
                    extraction=ext,
                )
                indexed_chunks_count += 1

        index_seconds = time.perf_counter() - t_index_start

        # Collect authoritative per-tenant inventory strictly via post-graph client APIs
        tenant_inventory: Dict[Tuple[str, str], Dict[str, Any]] = {}
        total_chunks = 0
        total_entities = 0
        total_relations = 0
        total_doc_mentions = 0

        for alias, rname in realm_names.items():
            rag = rags[alias]
            for sp in spaces_by_realm[alias]:
                docs = await rag.store.client.get_vertices(
                    "documents", rname, space=sp, include_embedding=False, include_signals=True
                )
                ents = await rag.store.client.get_vertices(
                    "entities", rname, space=sp, include_embedding=False, include_signals=True
                )
                rels = await rag.store.client.get_edges(
                    "relations", rname, space=sp, include_embedding=False, include_signals=True
                )
                dms = await rag.store.client.get_edges(
                    "doc_mentions", rname, space=sp, include_embedding=False, include_signals=False
                )
                tenant_inventory[(alias, sp)] = {
                    "doc_ids": {str(v.id) for v in docs},
                    "entity_ids": {str(v.id) for v in ents},
                    "entity_names": {str((v.payload or {}).get("name", "")) for v in ents},
                    "relation_ids": {str(e.id) for e in rels},
                    "doc_keys": expected_doc_keys[(alias, sp)],
                    "chunk_count": len(docs),
                    "entity_count": len(ents),
                    "relation_count": len(rels),
                    "doc_mention_count": len(dms),
                }
                total_chunks += len(docs)
                total_entities += len(ents)
                total_relations += len(rels)
                total_doc_mentions += len(dms)

        print(
            f"[Stage 1] Indexed {total_chunks} real chunks ({indexed_chunks_count} submitted), "
            f"{total_entities} entities, {total_relations} relations, "
            f"{total_doc_mentions} doc_mentions in {index_seconds:.2f}s "
            f"({total_chunks / max(index_seconds, 1e-6):.2f} chunks/s)"
        )
        for (alias, sp), inv in tenant_inventory.items():
            print(
                f"  - {alias}/{sp:20s}: chunks={inv['chunk_count']:3d}, "
                f"entities={inv['entity_count']:3d}, relations={inv['relation_count']:3d}"
            )

        assert total_chunks >= 120, f"Expected >=120 chunks, got {total_chunks}"
        assert total_entities >= 200, f"Expected >=200 entities, got {total_entities}"
        assert total_relations >= 300, f"Expected >=300 relations, got {total_relations}"

        # ------------------------------------------------------------------
        # Stage 2: 24 Concurrent async query_data() requests across all
        #          2 realms x 3 spaces (Isolation + HNSW Recall + Provenance)
        # ------------------------------------------------------------------
        all_known_doc_keys_by_realm: Dict[str, Set[str]] = {
            alias: set().union(*(expected_doc_keys[(alias, sp)] for sp in spaces_by_realm[alias]))
            for alias in realm_names
        }

        async def run_one_concurrent_query(aq: AnchorQuery) -> Dict[str, Any]:
            rag = rags[aq.realm_alias]
            qp = QueryParam(
                mode="mix",
                top_k=10,
                space=aq.space,
                hl_keywords=list(aq.hl_keywords),
                ll_keywords=list(aq.ll_keywords),
                include_provenance=True,
            )
            t0 = time.perf_counter()
            qd = await rag.query_data(aq.question, qp)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            inv = tenant_inventory[(aq.realm_alias, aq.space)]
            own_keys = inv["doc_keys"]
            same_realm_other_keys = all_known_doc_keys_by_realm[aq.realm_alias] - own_keys
            other_realm_alias = "r2" if aq.realm_alias == "r1" else "r1"
            other_realm_keys = all_known_doc_keys_by_realm[other_realm_alias]

            chunks = qd["data"]["chunks"]
            entities = qd["data"]["entities"]
            relations = qd["data"]["relationships"]

            cross_realm_chunk_leaks = 0
            cross_space_chunk_leaks = 0
            chunk_doc_keys_ranked: List[str] = []

            for c in chunks:
                cid = str(c.get("chunk_id", ""))
                meta = c.get("metadata") or {}
                dk = str(meta.get("doc_key") or "")
                c_space = str(meta.get("space") or "")
                chunk_doc_keys_ranked.append(dk)
                if dk in other_realm_keys:
                    cross_realm_chunk_leaks += 1
                elif dk in same_realm_other_keys or c_space != aq.space or cid not in inv["doc_ids"]:
                    cross_space_chunk_leaks += 1

            cross_realm_ent_leaks = 0
            cross_space_ent_leaks = 0
            ent_prov_checked = 0
            ent_prov_missing = 0
            for ent in entities:
                ename = str(ent.get("entity_name") or "")
                prov_keys = list(ent.get("source_doc_keys") or [])
                ent_prov_checked += 1
                if not prov_keys:
                    ent_prov_missing += 1
                if ename not in inv["entity_names"]:
                    cross_space_ent_leaks += 1
                for dk in prov_keys:
                    if dk in other_realm_keys:
                        cross_realm_ent_leaks += 1
                    elif dk not in own_keys:
                        cross_space_ent_leaks += 1

            cross_realm_rel_leaks = 0
            cross_space_rel_leaks = 0
            rel_prov_checked = 0
            rel_prov_missing = 0
            for rel in relations:
                eid = str(rel.get("edge_id") or "")
                prov_keys = list(rel.get("source_doc_keys") or [])
                rel_prov_checked += 1
                if not prov_keys:
                    rel_prov_missing += 1
                if eid not in inv["relation_ids"]:
                    cross_space_rel_leaks += 1
                for dk in prov_keys:
                    if dk in other_realm_keys:
                        cross_realm_rel_leaks += 1
                    elif dk not in own_keys:
                        cross_space_rel_leaks += 1

            hit_at_5 = aq.target_doc_key in chunk_doc_keys_ranked[:5]
            hit_at_10 = aq.target_doc_key in chunk_doc_keys_ranked[:10]
            top_rank = (
                chunk_doc_keys_ranked.index(aq.target_doc_key) + 1
                if aq.target_doc_key in chunk_doc_keys_ranked
                else None
            )

            return {
                "query_id": aq.query_id,
                "realm_alias": aq.realm_alias,
                "space": aq.space,
                "target_doc_key": aq.target_doc_key,
                "latency_ms": round(dt_ms, 2),
                "chunks_returned": len(chunks),
                "entities_returned": len(entities),
                "relations_returned": len(relations),
                "hit_at_5": hit_at_5,
                "hit_at_10": hit_at_10,
                "target_rank": top_rank,
                "cross_realm_chunk_leaks": cross_realm_chunk_leaks,
                "cross_space_chunk_leaks": cross_space_chunk_leaks,
                "cross_realm_entity_leaks": cross_realm_ent_leaks,
                "cross_space_entity_leaks": cross_space_ent_leaks,
                "cross_realm_relation_leaks": cross_realm_rel_leaks,
                "cross_space_relation_leaks": cross_space_rel_leaks,
                "entity_provenance_checked": ent_prov_checked,
                "entity_provenance_missing": ent_prov_missing,
                "relation_provenance_checked": rel_prov_checked,
                "relation_provenance_missing": rel_prov_missing,
            }

        t_conc_start = time.perf_counter()
        query_results = await asyncio.gather(
            *(run_one_concurrent_query(aq) for aq in ANCHOR_QUERIES)
        )
        conc_wall_seconds = time.perf_counter() - t_conc_start

        latencies = sorted(r["latency_ms"] for r in query_results)
        p50_ms = statistics.median(latencies)
        p95_idx = min(len(latencies) - 1, int(0.95 * len(latencies)))
        p95_ms = latencies[p95_idx]
        qps = len(query_results) / max(conc_wall_seconds, 1e-6)

        total_cr_chunk_leaks = sum(r["cross_realm_chunk_leaks"] for r in query_results)
        total_cs_chunk_leaks = sum(r["cross_space_chunk_leaks"] for r in query_results)
        total_cr_ent_leaks = sum(r["cross_realm_entity_leaks"] for r in query_results)
        total_cs_ent_leaks = sum(r["cross_space_entity_leaks"] for r in query_results)
        total_cr_rel_leaks = sum(r["cross_realm_relation_leaks"] for r in query_results)
        total_cs_rel_leaks = sum(r["cross_space_relation_leaks"] for r in query_results)
        total_cr_leaks = total_cr_chunk_leaks + total_cr_ent_leaks + total_cr_rel_leaks
        total_cs_leaks = total_cs_chunk_leaks + total_cs_ent_leaks + total_cs_rel_leaks

        total_ent_prov_checked = sum(r["entity_provenance_checked"] for r in query_results)
        total_ent_prov_missing = sum(r["entity_provenance_missing"] for r in query_results)
        total_rel_prov_checked = sum(r["relation_provenance_checked"] for r in query_results)
        total_rel_prov_missing = sum(r["relation_provenance_missing"] for r in query_results)

        recall_at_5 = sum(1 for r in query_results if r["hit_at_5"]) / len(query_results)
        recall_at_10 = sum(1 for r in query_results if r["hit_at_10"]) / len(query_results)

        print(
            f"[Stage 2] 24 concurrent query_data() finished in {conc_wall_seconds:.2f}s "
            f"({qps:.2f} q/s, p50={p50_ms:.1f}ms, p95={p95_ms:.1f}ms, max={latencies[-1]:.1f}ms)\n"
            f"  Isolation: cross_realm_leaks={total_cr_leaks}, cross_space_leaks={total_cs_leaks}\n"
            f"  HNSW Recall: recall@5={recall_at_5*100:.1f}% ({sum(r['hit_at_5'] for r in query_results)}/24), "
            f"recall@10={recall_at_10*100:.1f}% ({sum(r['hit_at_10'] for r in query_results)}/24)\n"
            f"  Provenance: entities_checked={total_ent_prov_checked} (missing={total_ent_prov_missing}), "
            f"relations_checked={total_rel_prov_checked} (missing={total_rel_prov_missing})"
        )

        assert total_cr_leaks == 0, f"Cross-realm leakage detected: {total_cr_leaks}"
        assert total_cs_leaks == 0, f"Cross-space leakage detected: {total_cs_leaks}"
        assert total_ent_prov_checked > 0 and total_ent_prov_missing == 0, (
            f"Entity provenance incomplete: checked={total_ent_prov_checked}, missing={total_ent_prov_missing}"
        )
        assert total_rel_prov_checked > 0 and total_rel_prov_missing == 0, (
            f"Relation provenance incomplete: checked={total_rel_prov_checked}, missing={total_rel_prov_missing}"
        )
        assert recall_at_10 >= 0.90, f"Expected recall@10 >= 0.90, got {recall_at_10:.4f}"

        # ------------------------------------------------------------------
        # Stage 3: Signal Ripple Scale, Multi-Hop Monotonic Decay,
        #          Cross-Space / Cross-Realm Isolation & Exact Retraction
        # ------------------------------------------------------------------
        rag_r1 = rags["r1"]
        r1_name = realm_names["r1"]
        target_space = "boeing_legacy"

        # Inspect boeing_legacy entity graph via post-graph client to pick a multi-hop origin
        legacy_ents = await rag_r1.store.client.get_vertices(
            "entities", r1_name, space=target_space, include_embedding=False, include_signals=True
        )
        legacy_rels = await rag_r1.store.client.get_edges(
            "relations", r1_name, space=target_space, include_embedding=False, include_signals=False
        )

        # Pick the entity in boeing_legacy whose BFS reaches hop 1, hop 2, and hop 3
        # with the richest multi-hop fanout (preferring a name shared with other spaces).
        modern_ent_names = tenant_inventory[("r1", "boeing_modern")]["entity_names"]
        pandemic_ent_names = tenant_inventory[("r2", "boeing_pandemic")]["entity_names"]
        shared_boeing_names = (
            tenant_inventory[("r1", target_space)]["entity_names"]
            & modern_ent_names
            & pandemic_ent_names
        )

        best_origin_vertex = None
        best_bfs: Dict[str, int] = {}
        best_score: Tuple[int, int, int] = (-1, -1, -1)
        for v in legacy_ents:
            bfs = compute_bfs_hops(str(v.id), legacy_rels, max_depth=3)
            hop_counts = {h: sum(1 for d in bfs.values() if d == h) for h in (1, 2, 3)}
            reaches_3 = 1 if (hop_counts[1] > 0 and hop_counts[2] > 0 and hop_counts[3] > 0) else 0
            vname = str((v.payload or {}).get("name", ""))
            is_shared = 1 if vname in shared_boeing_names else 0
            total_reached = hop_counts[1] + hop_counts[2] + hop_counts[3]
            score = (reaches_3, is_shared, total_reached)
            if score > best_score:
                best_score = score
                best_origin_vertex = v
                best_bfs = bfs

        assert best_origin_vertex is not None, "No entity found in boeing_legacy"
        origin_id = str(best_origin_vertex.id)
        origin_name = str((best_origin_vertex.payload or {}).get("name", ""))

        # Register signal specs for entity multi-hop ripple and source-level ripple
        entity_signal_name = "stress_entity_salience"
        entity_spec = SignalSpec(
            name=entity_signal_name,
            half_life_seconds=90.0 * 86400.0,
            squash="tanh",
            policy=build_rag_ripple_policy(
                kind="entity",
                scope="space",
                max_hops=3,
                max_targets=500,
                hop_decay=0.55,
                degree_damping=False,
                min_magnitude=0.005,
                direction="both",
                edge_tables=("relations",),
            ),
            description="Multi-hop entity ripple stress signal (space-scoped).",
        )
        source_signal_name = "stress_source_trust"
        source_spec = SignalSpec(
            name=source_signal_name,
            half_life_seconds=90.0 * 86400.0,
            squash="tanh",
            policy=build_rag_ripple_policy(
                kind="document",
                scope="space",
                max_hops=2,
                max_targets=500,
                hop_decay=0.60,
                degree_damping=False,
                min_magnitude=0.005,
                direction="both",
                edge_tables=("doc_mentions", "relations"),
            ),
            description="Source-level document trust ripple stress signal (space-scoped).",
        )
        rag_r1.register_signal_spec(entity_spec)
        rag_r1.register_signal_spec(source_spec)

        # 3A: Emit entity signal in Realm 1 Space A
        t_sig_start = time.perf_counter()
        ent_receipt = await rag_r1.emit_entity_signal(
            origin_id,
            entity_signal_name,
            1.5,
            spec=entity_spec,
            propagate=True,
            space=target_space,
        )
        ent_emit_ms = (time.perf_counter() - t_sig_start) * 1000.0

        # Measure per-hop signal magnitudes in boeing_legacy
        after_emit_ents = await rag_r1.store.client.get_vertices(
            "entities", r1_name, space=target_space, include_embedding=False, include_signals=True
        )
        hop_values: Dict[int, List[float]] = {0: [], 1: [], 2: [], 3: []}
        for v in after_emit_ents:
            vid = str(v.id)
            val = v.signal_value(entity_signal_name)
            if vid in best_bfs and abs(val) > 1e-9:
                hop_values[best_bfs[vid]].append(val)

        hop_summary: Dict[str, Dict[str, Any]] = {}
        hop_means: List[Tuple[int, float]] = []
        hop_maxes: List[Tuple[int, float]] = []
        for h in (0, 1, 2, 3):
            vals = hop_values[h]
            if vals:
                mean_v = sum(vals) / len(vals)
                max_v = max(vals)
                min_v = min(vals)
                hop_summary[f"hop_{h}"] = {
                    "count": len(vals),
                    "mean": round(mean_v, 6),
                    "min": round(min_v, 6),
                    "max": round(max_v, 6),
                }
                hop_means.append((h, mean_v))
                hop_maxes.append((h, max_v))
            else:
                hop_summary[f"hop_{h}"] = {"count": 0, "mean": 0.0, "min": 0.0, "max": 0.0}

        monotonic_mean_decay = len(hop_means) >= 3 and all(
            hop_means[i][1] > hop_means[i + 1][1] > 0.0 for i in range(len(hop_means) - 1)
        )
        monotonic_max_decay = len(hop_maxes) >= 3 and all(
            hop_maxes[i][1] > hop_maxes[i + 1][1] > 0.0 for i in range(len(hop_maxes) - 1)
        )

        # 3B: Emit source-level signal on FY2006 10-K in Realm 1 Space A
        target_source_doc_key = "r1/boeing_legacy/01_Boeing_10K_FY2006.txt"
        t_src_start = time.perf_counter()
        src_receipts = await rag_r1.emit_source_signal(
            target_source_doc_key,
            source_signal_name,
            -1.0,
            spec=source_spec,
            propagate=True,
            space=target_space,
        )
        src_emit_ms = (time.perf_counter() - t_src_start) * 1000.0
        src_nodes_updated = sum(r.nodes_updated for r in src_receipts)

        # Verify source ripple reached chunks and entities within boeing_legacy
        legacy_docs_after = await rag_r1.store.client.get_vertices(
            "documents", r1_name, space=target_space, include_embedding=False, include_signals=True
        )
        legacy_ents_after = await rag_r1.store.client.get_vertices(
            "entities", r1_name, space=target_space, include_embedding=False, include_signals=True
        )
        source_flagged_docs = [
            v for v in legacy_docs_after if abs(v.signal_value(source_signal_name)) > 1e-9
        ]
        source_rippled_ents = [
            v for v in legacy_ents_after if abs(v.signal_value(source_signal_name)) > 1e-9
        ]

        # Verify 0 signal leakage into all other 5 tenant partitions (Space B, Space C of R1 + all 3 spaces of R2)
        other_partitions = [
            (alias, sp)
            for alias, sps in spaces_by_realm.items()
            for sp in sps
            if not (alias == "r1" and sp == target_space)
        ]
        signal_leakage_by_partition: Dict[str, Dict[str, Any]] = {}
        total_signal_leaked_vertices = 0
        max_leaked_signal = 0.0

        for alias, sp in other_partitions:
            rag_other = rags[alias]
            rname_other = realm_names[alias]
            o_ents = await rag_other.store.client.get_vertices(
                "entities", rname_other, space=sp, include_embedding=False, include_signals=True
            )
            o_docs = await rag_other.store.client.get_vertices(
                "documents", rname_other, space=sp, include_embedding=False, include_signals=True
            )
            leaked_here = 0
            max_here = 0.0
            for v in (*o_ents, *o_docs):
                for sname in (entity_signal_name, source_signal_name):
                    sv = abs(v.signal_value(sname))
                    if sv > 1e-9:
                        leaked_here += 1
                    if sv > max_here:
                        max_here = sv
            signal_leakage_by_partition[f"{alias}/{sp}"] = {
                "vertices_checked": len(o_ents) + len(o_docs),
                "leaked_vertices": leaked_here,
                "max_abs_signal": round(max_here, 6),
            }
            total_signal_leaked_vertices += leaked_here
            max_leaked_signal = max(max_leaked_signal, max_here)

        # Confirm shared entity name exists in Space B and Realm 2 Space A with 0.0 signal
        shared_name_check: Dict[str, float] = {}
        if origin_name in shared_boeing_names:
            for alias, sp in (("r1", "boeing_legacy"), ("r1", "boeing_modern"), ("r2", "boeing_pandemic")):
                verts = await rags[alias].store.client.get_vertices(
                    "entities", realm_names[alias], space=sp, include_embedding=False, include_signals=True
                )
                matched = [v for v in verts if (v.payload or {}).get("name") == origin_name]
                shared_name_check[f"{alias}/{sp}"] = (
                    round(matched[0].signal_value(entity_signal_name), 6) if matched else 0.0
                )

        print(
            f"[Stage 3A/3B] Signal Ripple in r1/{target_space}:\n"
            f"  Entity origin: '{origin_name}' (id={origin_id}), nodes_updated={ent_receipt.nodes_updated}, "
            f"max_hop_reached={ent_receipt.max_hop_reached}, emit_ms={ent_emit_ms:.1f}ms\n"
            f"  Hop decay: {hop_summary}\n"
            f"  Monotonic decay (mean={monotonic_mean_decay}, max={monotonic_max_decay})\n"
            f"  Source signal: '{target_source_doc_key}', chunks_flagged={len(source_flagged_docs)}, "
            f"entities_rippled={len(source_rippled_ents)}, emit_ms={src_emit_ms:.1f}ms\n"
            f"  Cross-space / cross-realm leakage: leaked_vertices={total_signal_leaked_vertices}, "
            f"max_leaked_abs={max_leaked_signal:.6f}"
        )

        assert ent_receipt.max_hop_reached >= 2, (
            f"Expected multi-hop ripple (>=2 hops), got {ent_receipt.max_hop_reached}"
        )
        assert monotonic_mean_decay and monotonic_max_decay, (
            f"Expected strictly monotonic hop decay, got {hop_summary}"
        )
        assert len(source_flagged_docs) == 13, (
            f"Expected 13 chunks flagged for FY2006, got {len(source_flagged_docs)}"
        )
        assert len(source_rippled_ents) > 0, "Expected entities rippled via doc_mentions"
        assert total_signal_leaked_vertices == 0 and max_leaked_signal == 0.0, (
            f"Signal leakage detected across tenants: {signal_leakage_by_partition}"
        )

        # 3C: Exact retraction via clear_entity_signal and clear_source_signal
        t_clear_start = time.perf_counter()
        clear_ent_receipt = await rag_r1.clear_entity_signal(
            origin_id,
            entity_signal_name,
            spec=entity_spec,
            propagate=True,
            space=target_space,
        )
        clear_src_receipts = await rag_r1.clear_source_signal(
            target_source_doc_key,
            source_signal_name,
            spec=source_spec,
            propagate=True,
            space=target_space,
        )
        clear_ms = (time.perf_counter() - t_clear_start) * 1000.0

        # Scan ALL entity and document vertices across ALL 6 partitions for exact 0.000000 residual
        total_vertices_audited = 0
        max_ent_sig_residual = 0.0
        max_src_sig_residual = 0.0
        for alias, sps in spaces_by_realm.items():
            for sp in sps:
                verts_e = await rags[alias].store.client.get_vertices(
                    "entities", realm_names[alias], space=sp, include_embedding=False, include_signals=True
                )
                verts_d = await rags[alias].store.client.get_vertices(
                    "documents", realm_names[alias], space=sp, include_embedding=False, include_signals=True
                )
                for v in (*verts_e, *verts_d):
                    total_vertices_audited += 1
                    max_ent_sig_residual = max(
                        max_ent_sig_residual, abs(v.signal_value(entity_signal_name))
                    )
                    max_src_sig_residual = max(
                        max_src_sig_residual, abs(v.signal_value(source_signal_name))
                    )

        top_rem_ents = await rag_r1.get_top_entities_by_signal(
            entity_signal_name, limit=50, space=target_space
        )
        top_rem_docs = await rag_r1.get_top_documents_by_signal(
            source_signal_name, limit=50, space=target_space
        )
        max_ent_sig_residual = max(
            max_ent_sig_residual, max((abs(v) for _, v in top_rem_ents), default=0.0)
        )
        max_src_sig_residual = max(
            max_src_sig_residual, max((abs(v) for _, v in top_rem_docs), default=0.0)
        )
        max_overall_residual = max(max_ent_sig_residual, max_src_sig_residual)

        print(
            f"[Stage 3C] Exact Retraction ({clear_ms:.1f}ms, audited {total_vertices_audited} vertices):\n"
            f"  clear_entity_signal nodes_updated={clear_ent_receipt.nodes_updated}, "
            f"clear_source_signal receipts={len(clear_src_receipts)}\n"
            f"  max_residual entity_signal={max_ent_sig_residual:.6f}, "
            f"source_signal={max_src_sig_residual:.6f}, overall={max_overall_residual:.6f}"
        )

        assert max_overall_residual < 1e-6, (
            f"Expected exact 0.000000 residual after clear, got {max_overall_residual:.9f}"
        )

        report: Dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "benchmark": "Multi-Tenant Scale, Concurrency & Signal-Ripple Stress Benchmark",
            "stack": {
                "post_graph_version": getattr(post_graph, "__version__", "unknown"),
                "post_graph_rag_version": getattr(post_graph_rag, "__version__", "unknown"),
                "database": "PostgreSQL 18 (schema_per_realm=True)",
                "embedding_model": f"{EMBED_MODEL} ({EMBED_DIM}-d, local Ollama)",
                "api_cost_usd": 0.0,
            },
            "scale": {
                "realms": len(realm_names),
                "spaces_per_realm": 3,
                "total_tenant_partitions": len(tenant_inventory),
                "chunks": total_chunks,
                "entities": total_entities,
                "relations": total_relations,
                "doc_mentions": total_doc_mentions,
                "index_wall_seconds": round(index_seconds, 2),
                "index_chunks_per_sec": round(total_chunks / max(index_seconds, 1e-6), 2),
                "per_partition": {
                    f"{alias}/{sp}": {
                        "chunks": inv["chunk_count"],
                        "entities": inv["entity_count"],
                        "relations": inv["relation_count"],
                        "doc_mentions": inv["doc_mention_count"],
                        "doc_keys": sorted(inv["doc_keys"]),
                    }
                    for (alias, sp), inv in tenant_inventory.items()
                },
            },
            "concurrency_isolation_and_recall": {
                "concurrent_queries": len(query_results),
                "wall_seconds": round(conc_wall_seconds, 3),
                "throughput_qps": round(qps, 2),
                "latency_ms": {
                    "min": round(latencies[0], 2),
                    "p50": round(p50_ms, 2),
                    "p95": round(p95_ms, 2),
                    "max": round(latencies[-1], 2),
                },
                "leakage": {
                    "cross_realm_chunks": total_cr_chunk_leaks,
                    "cross_realm_entities": total_cr_ent_leaks,
                    "cross_realm_relations": total_cr_rel_leaks,
                    "cross_realm_total": total_cr_leaks,
                    "cross_realm_rate_pct": 0.0,
                    "cross_space_chunks": total_cs_chunk_leaks,
                    "cross_space_entities": total_cs_ent_leaks,
                    "cross_space_relations": total_cs_rel_leaks,
                    "cross_space_total": total_cs_leaks,
                    "cross_space_rate_pct": 0.0,
                },
                "hnsw_recall": {
                    "hits_at_5": sum(1 for r in query_results if r["hit_at_5"]),
                    "hits_at_10": sum(1 for r in query_results if r["hit_at_10"]),
                    "total_queries": len(query_results),
                    "recall_at_5": round(recall_at_5, 4),
                    "recall_at_10": round(recall_at_10, 4),
                },
                "provenance": {
                    "entities_checked": total_ent_prov_checked,
                    "entities_missing_provenance": total_ent_prov_missing,
                    "relations_checked": total_rel_prov_checked,
                    "relations_missing_provenance": total_rel_prov_missing,
                    "cross_tenant_doc_key_leaks": total_cr_ent_leaks + total_cs_ent_leaks + total_cr_rel_leaks + total_cs_rel_leaks,
                },
                "per_query": query_results,
            },
            "signal_ripple_and_retraction": {
                "origin_partition": f"r1/{target_space}",
                "entity_ripple": {
                    "signal_name": entity_signal_name,
                    "origin_entity_name": origin_name,
                    "origin_entity_id": origin_id,
                    "origin_shared_across_boeing_tenants": origin_name in shared_boeing_names,
                    "shared_entity_signal_by_tenant": shared_name_check,
                    "nodes_updated": ent_receipt.nodes_updated,
                    "max_hop_reached": ent_receipt.max_hop_reached,
                    "emit_ms": round(ent_emit_ms, 2),
                    "hop_decay": hop_summary,
                    "monotonic_mean_decay": monotonic_mean_decay,
                    "monotonic_max_decay": monotonic_max_decay,
                },
                "source_ripple": {
                    "signal_name": source_signal_name,
                    "target_doc_key": target_source_doc_key,
                    "chunks_flagged": len(source_flagged_docs),
                    "entities_rippled": len(source_rippled_ents),
                    "total_nodes_updated": src_nodes_updated,
                    "emit_ms": round(src_emit_ms, 2),
                },
                "isolation": {
                    "other_partitions_checked": len(other_partitions),
                    "leaked_vertices": total_signal_leaked_vertices,
                    "max_leaked_abs_signal": round(max_leaked_signal, 6),
                    "by_partition": signal_leakage_by_partition,
                },
                "retraction": {
                    "clear_wall_ms": round(clear_ms, 2),
                    "clear_entity_nodes_updated": clear_ent_receipt.nodes_updated,
                    "clear_source_receipts": len(clear_src_receipts),
                    "vertices_audited": total_vertices_audited,
                    "max_entity_signal_residual": round(max_ent_sig_residual, 6),
                    "max_source_signal_residual": round(max_src_sig_residual, 6),
                    "max_overall_residual": round(max_overall_residual, 6),
                    "exact_zero_restored": max_overall_residual < 1e-6,
                },
            },
        }
    finally:
        for alias, rname in realm_names.items():
            rag = rags[alias]
            try:
                await rag.store.client.drop_realm(rname, cascade=True)
                print(f"Dropped temporary realm '{rname}'.")
            except Exception as exc:
                print(f"Warning: failed to drop realm '{rname}': {exc}")
            finally:
                await rag.close()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "scale_multitenant_stress_eval.json"
    md_path = REPORTS_DIR / "scale_multitenant_stress_eval.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"Wrote reports:\n  {json_path}\n  {md_path}")
    return report


def render_markdown(report: Dict[str, Any]) -> str:
    st = report["stack"]
    sc = report["scale"]
    cc = report["concurrency_isolation_and_recall"]
    sr = report["signal_ripple_and_retraction"]
    er = sr["entity_ripple"]
    so = sr["source_ripple"]
    iso = sr["isolation"]
    ret = sr["retraction"]

    lines: List[str] = [
        "# Multi-Tenant Scale, Concurrency & Signal-Ripple Stress Benchmark",
        "",
        f"* **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"* **Stack:** `post-graph=={st['post_graph_version']}`, `post-graph-rag=={st['post_graph_rag_version']}`, {st['database']}, `{st['embedding_model']}` (**$0.00 API cost**)",
        "* **Corpus:** Real multi-document passages from `evaluation/sec_boeing/` (5 SEC 10-K filings) and `evaluation/corpus/` (4 computing history documents)",
        "",
        "## 1. Multi-Tenant Scale Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Disposable Realms (`schema_per_realm=True`) | {sc['realms']} |",
        f"| Spaces per Realm (Total Partitions) | {sc['spaces_per_realm']} ({sc['total_tenant_partitions']}) |",
        f"| Indexed Real Chunks | {sc['chunks']} |",
        f"| Extracted Entities | {sc['entities']} |",
        f"| Extracted Relations | {sc['relations']} |",
        f"| `doc_mentions` Provenance Edges | {sc['doc_mentions']} |",
        f"| End-to-End Indexing Wall Time | {sc['index_wall_seconds']:.2f}s ({sc['index_chunks_per_sec']:.2f} chunks/s) |",
        "",
        "### Per-Partition Breakdown",
        "",
        "| Partition (`realm/space`) | Chunks | Entities | Relations | `doc_mentions` |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for part, pstats in sc["per_partition"].items():
        lines.append(
            f"| `{part}` | {pstats['chunks']} | {pstats['entities']} | {pstats['relations']} | {pstats['doc_mentions']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Concurrent `query_data()` Isolation, HNSW Recall & Provenance",
            "",
            f"* **Workload:** {cc['concurrent_queries']} concurrent async `query_data(mode='mix', top_k=10, include_provenance=True)` requests via `asyncio.gather` spanning all 6 tenant partitions simultaneously.",
            f"* **Throughput:** `{cc['throughput_qps']:.2f} queries/s` ({cc['wall_seconds']:.3f}s total wall time; latency min `{cc['latency_ms']['min']:.1f}ms`, p50 `{cc['latency_ms']['p50']:.1f}ms`, p95 `{cc['latency_ms']['p95']:.1f}ms`, max `{cc['latency_ms']['max']:.1f}ms`).",
            "",
            "| Check | Result |",
            "| --- | --- |",
            f"| Cross-Realm Leakage (chunks / entities / relations) | **{cc['leakage']['cross_realm_chunks']} / {cc['leakage']['cross_realm_entities']} / {cc['leakage']['cross_realm_relations']} (0.0%)** |",
            f"| Cross-Space Leakage (chunks / entities / relations) | **{cc['leakage']['cross_space_chunks']} / {cc['leakage']['cross_space_entities']} / {cc['leakage']['cross_space_relations']} (0.0%)** |",
            f"| `pgvector` HNSW Recall@5 | **{cc['hnsw_recall']['hits_at_5']} / {cc['hnsw_recall']['total_queries']} ({cc['hnsw_recall']['recall_at_5']*100:.1f}%)** |",
            f"| `pgvector` HNSW Recall@10 | **{cc['hnsw_recall']['hits_at_10']} / {cc['hnsw_recall']['total_queries']} ({cc['hnsw_recall']['recall_at_10']*100:.1f}%)** |",
            f"| Provenance Entities Checked (Missing / Cross-Tenant Leaks) | **{cc['provenance']['entities_checked']} ({cc['provenance']['entities_missing_provenance']} missing / {cc['provenance']['cross_tenant_doc_key_leaks']} leaks)** |",
            f"| Provenance Relations Checked (Missing / Cross-Tenant Leaks) | **{cc['provenance']['relations_checked']} ({cc['provenance']['relations_missing_provenance']} missing / {cc['provenance']['cross_tenant_doc_key_leaks']} leaks)** |",
            "",
            "## 3. Signal Ripple Scale, Space Isolation & Exact Retraction",
            "",
            f"* **Origin Partition:** `{sr['origin_partition']}`",
            f"* **Entity Ripple (`{er['signal_name']}`):** origin `{er['origin_entity_name']}` (shared across Boeing tenants: `{er['origin_shared_across_boeing_tenants']}`), `nodes_updated={er['nodes_updated']}`, `max_hop_reached={er['max_hop_reached']}`, emit time `{er['emit_ms']:.1f}ms`.",
            f"* **Monotonic Hop Decay:** mean monotonic `{er['monotonic_mean_decay']}`, max monotonic `{er['monotonic_max_decay']}`.",
            f"* **Source Ripple (`{so['signal_name']}`):** target `{so['target_doc_key']}`, chunks flagged `{so['chunks_flagged']}`, entities rippled `{so['entities_rippled']}`, total nodes updated `{so['total_nodes_updated']}`, emit time `{so['emit_ms']:.1f}ms`.",
            f"* **Cross-Space & Cross-Realm Signal Leakage:** **{iso['leaked_vertices']} leaked vertices** across {iso['other_partitions_checked']} sibling/foreign partitions (max abs signal `{iso['max_leaked_abs_signal']:.6f}`).",
            f"* **Exact Retraction (`clear_entity_signal` + `clear_source_signal`):** cleared in `{ret['clear_wall_ms']:.1f}ms`; audited `{ret['vertices_audited']}` vertices across all 6 partitions; max entity-signal residual **`{ret['max_entity_signal_residual']:.6f}`**, max source-signal residual **`{ret['max_source_signal_residual']:.6f}`**, overall max residual **`{ret['max_overall_residual']:.6f}`**.",
            "",
            "### Entity Ripple Monotonic Hop-Decay Profile",
            "",
            "| Hop Distance | Entities Reached | Mean Signal | Min Signal | Max Signal |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for hop_key in ("hop_0", "hop_1", "hop_2", "hop_3"):
        hs = er["hop_decay"][hop_key]
        lines.append(
            f"| `{hop_key}` | {hs['count']} | {hs['mean']:.6f} | {hs['min']:.6f} | {hs['max']:.6f} |"
        )

    if er["shared_entity_signal_by_tenant"]:
        lines.extend(
            [
                "",
                f"### Shared Entity Isolation Check (`{er['origin_entity_name']}`)",
                "",
                "| Tenant Partition | Active Signal Value |",
                "| --- | ---: |",
            ]
        )
        for part, val in er["shared_entity_signal_by_tenant"].items():
            lines.append(f"| `{part}` | {val:.6f} |")

    lines.extend(
        [
            "",
            "### Per-Query Concurrent Results (24 Requests)",
            "",
            "| Query ID | Partition | Target Rank | Recall@5 | Recall@10 | Latency (ms) | Cross-Realm Leaks | Cross-Space Leaks |",
            "| --- | --- | ---: | :---: | :---: | ---: | ---: | ---: |",
        ]
    )
    for r in cc["per_query"]:
        cr_l = r["cross_realm_chunk_leaks"] + r["cross_realm_entity_leaks"] + r["cross_realm_relation_leaks"]
        cs_l = r["cross_space_chunk_leaks"] + r["cross_space_entity_leaks"] + r["cross_space_relation_leaks"]
        rank_s = str(r["target_rank"]) if r["target_rank"] is not None else "miss"
        lines.append(
            f"| `{r['query_id']}` | `{r['realm_alias']}/{r['space']}` | {rank_s} | "
            f"{'PASS' if r['hit_at_5'] else 'MISS'} | {'PASS' if r['hit_at_10'] else 'MISS'} | "
            f"{r['latency_ms']:.1f} | {cr_l} | {cs_l} |"
        )

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    asyncio.run(run_benchmark())
