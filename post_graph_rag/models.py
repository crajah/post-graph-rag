"""Data models for post-graph-rag including DocumentMetadata, QueryParam, KeywordResult, and Concept types."""
import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

CONCEPT_HIERARCHY_RELATIONS = ("is_a", "part_of")
CONCEPT_ASSOCIATION_RELATIONS = (
    "contrasts_with",
    "depends_on",
    "relates_to",
    "overlaps_with",
    "disjoint_with",
)
ENTITY_CONCEPT_RELATIONS = ("instance_of", "exemplifies", "implements")
RELATION_CONCEPT_RELATIONS = ("supports", "contradicts")
COMMUNITY_CONCEPT_RELATIONS = ("covers",)
CONCEPT_REALM_SPACE = "__concepts_realm__"


@dataclass
class DocumentMetadata:
    """Structured document metadata for knowledge graph indexing and retrieval.
    
    All fields are optional to accommodate unstructured strings, snippets, and structured files.
    """
    source: Optional[str] = None        # e.g., URL, file path, API source
    category: Optional[str] = None      # e.g., "manuals", "contracts", "research"
    collection: Optional[str] = None    # e.g., "engineering_wiki", "q3_reports"
    document: Optional[str] = None      # e.g., "architecture_spec.pdf", "user_guide.md"
    page: Optional[int] = None          # e.g., Page number (1-based)
    paragraph: Optional[int] = None     # e.g., Paragraph index (1-based)
    space: Optional[str] = None         # e.g., Sub-grouping space ("production", "sandbox")

    # Identity, used to recognise a document across re-indexing runs. Both are
    # normally set by the engine, but are first-class fields rather than `extra`
    # entries so callers can read and compare them directly.
    doc_key: Optional[str] = None       # Stable document identity (source, else title)
    content_hash: Optional[str] = None  # Digest of this chunk's text; differs iff the text changed

    extra: Dict[str, Any] = field(default_factory=dict) # Any additional custom key-value pairs

    def to_dict(self) -> Dict[str, Any]:
        """Convert DocumentMetadata to dictionary representation, omitting None values."""
        res = {
            "source": self.source,
            "category": self.category,
            "collection": self.collection,
            "document": self.document,
            "page": self.page,
            "paragraph": self.paragraph,
            "space": self.space,
            "doc_key": self.doc_key,
            "content_hash": self.content_hash,
        }
        if self.extra:
            res.update(self.extra)
        return {k: v for k, v in res.items() if v is not None}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DocumentMetadata":
        """Reconstruct DocumentMetadata from dictionary data."""
        if not data:
            return cls()
        known_keys = {"source", "category", "collection", "document", "page", "paragraph",
                      "space", "doc_key", "content_hash"}
        known_args = {k: data[k] for k in known_keys if k in data}
        extra_args = {k: v for k, v in data.items() if k not in known_keys}
        return cls(**known_args, extra=extra_args)

@dataclass
class DocumentContext:
    """Context supplied to extraction alongside a chunk.

    A chunk taken from the middle of a document is full of references that only
    resolve against what came before it ("he", "the engine", "his father").
    Extracting it blind produces unresolvable vertices and misattributed
    relations, so callers pass what is known about the surrounding document.
    """
    title: Optional[str] = None          # e.g. "Charles Babbage"
    source: Optional[str] = None         # e.g. the URL or file path
    summary: Optional[str] = None        # running summary of preceding chunks
    known_entities: List[str] = field(default_factory=list)  # canonical names seen so far

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "source": self.source,
            "summary": self.summary,
            "known_entities": self.known_entities,
        }


@dataclass
class KeywordResult:
    """Dual-level keyword extraction result."""
    high_level_keywords: List[str] = field(default_factory=list)
    low_level_keywords: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "high_level": self.high_level_keywords,
            "low_level": self.low_level_keywords
        }

def document_key(source: Optional[str], document: Optional[str]) -> str:
    """Stable identity for a document across re-indexing runs.

    Both parts are used. Preferring the source alone was a trap: a caller that
    passes a constant source — a corpus name rather than a path — collapses every
    document onto one key, and since a matching key means *re-index*, each
    document deletes the one before it. That failed silently in an ECT-QA run,
    where 80 transcripts shared ``source="ect"`` and the graph ended up holding
    only the last quarter of each company, 92% of its relations dormant.

    Combining them costs the case where a file is renamed but keeps its path:
    the title moves, so the key moves, and the re-index appends instead of
    replacing. That is a duplicate — visible, and recoverable by deleting it.
    The alternative failure mode destroys data and looks like nothing happened.
    """
    src = (source or "").strip()
    doc = (document or "").strip()
    if src and doc:
        return f"{src}::{doc}"
    return src or doc or "unkeyed"


def content_hash(text: str) -> str:
    """Digest used to tell an unchanged chunk from an edited one."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


@dataclass
class QueryParam:
    """Configuration parameters controlling RAG retrieval and synthesis behavior."""
    mode: str = "mix"                           # "mix", "local", "global", "hybrid", "naive", or "bypass"
    top_k: int = 5                              # Top items to retrieve
    # Context budgets, in tokens. None -- the default -- means unlimited:
    # everything retrieved is sent. The former 4000-token default silently
    # withheld evidence the retriever had already found, which is the worse
    # failure: a model answering "no information available" while the answer
    # sat in a discarded passage. Set an integer to cap context for cost or
    # for a model with a small window.
    max_total_tokens: Optional[int] = None      # Total context token budget
    max_entity_tokens: Optional[int] = None     # Max entity context token budget
    max_relation_tokens: Optional[int] = None   # Max relation context token budget
    response_type: str = "Multiple Paragraphs"  # Expected answer formatting
    stream: bool = False                        # Stream response chunks if True
    only_need_context: bool = False             # Return raw context without synthesis if True
    space: Optional[str] = None                 # Optional space filter ("production", "sandbox")
    community_level: Optional[int] = None       # Restrict community retrieval to one hierarchy level; None = all levels
    as_of: Optional[str] = None                 # Only relations VALID at this date ("1625", "1625-06-12")
    # The second temporal axis: the graph as this system believed it at an
    # instant, rather than the world as it was. A filing published in 2024 can
    # assert something true in 2019, so `as_of` and `as_believed_at` select
    # different rows and answer different questions — "what was true then"
    # against "what did we know then". The latter is what reproduces a past
    # answer or audits a decision.
    as_believed_at: Optional[str] = None        # Graph as known at this ISO instant
    include_superseded: Optional[bool] = None   # Include relations a later assertion replaced

    # Additional retrieval texts whose candidates merge into the same pools
    # before ranking. A question comparing two events embeds as one vector that
    # resembles neither event, so the second event's facts sit below the cutoff
    # however large top_k is. Retrieving each event separately is the fix; the
    # fusion step already knows how to rank candidates from several sources.
    subqueries: Optional[List[str]] = None
    max_hops: Optional[int] = None              # Hops to walk from a matched entity (None = config default)
    direction: str = "out"                      # Neighborhood walk direction: "out", "in", or "both"
    conversation_history: List[Dict[str, str]] = field(default_factory=list) # Multi-turn chat history
    hl_keywords: List[str] = field(default_factory=list) # Custom high-level search terms
    ll_keywords: List[str] = field(default_factory=list) # Custom low-level search terms
    use_concepts: Optional[bool] = None         # Enable semantic concept overlay retrieval (None = config.use_concepts)
    max_concept_tokens: Optional[int] = None    # Optional token budget for the Concepts prompt section
    concept_max_depth: Optional[int] = None     # Max downward DAG depth from matched concepts (None = config default)
    signal_channel: Optional[str] = None        # Signal channel for retrieval modulation (None = config default when enabled)
    signal_weight: Optional[float] = None       # Multiplicative signal weight in [0, 1] (None = config default)
    min_signal: Optional[float] = None          # Optional floor in [-1, 1] to filter strongly negative items
    include_signals_in_context: Optional[bool] = None  # Include compact decayed signal tags in LLM context
    include_provenance: Optional[bool] = None   # Attach batched source_doc_keys to entities and relationships
    use_value_ranking: Optional[bool] = None    # Enable value-aware retrieval modulation (None = config default)
    value_context: Optional[str] = None         # Optional goal/context for value predictions (e.g. "date_night")
    value_weight: Optional[float] = None        # Multiplicative value modulation weight in [0, 1]
    min_value: Optional[float] = None           # Optional floor in [-1, 1] filtering low-value items
    include_value_in_context: Optional[bool] = None  # Render compact value tags in synthesis prompts
    use_pgm: Optional[bool] = None              # Run lazy bi-temporal-safe query-time subgraph BP
    min_posterior_prob: Optional[float] = None  # Optional posterior floor in [0, 1] when PGM is active
    include_beliefs_in_context: Optional[bool] = None  # Render calibrated belief tags into synthesis prompts
    pgm_evidence: Optional[Dict[str, str]] = None      # Counterfactual evidence clamping map for BP
    use_decision_policy: Optional[bool] = None         # Annotate retrieved context with Bayesian decision verdicts
    decision_domain: Optional[str] = None              # Optional domain label for decision stakes/trust evaluation
    decision_stakes: Optional[str] = None              # Optional stakes override ("low", "medium", "high")


@dataclass
class CommunityCoverage:
    """How much retrieval attention a community has received."""
    community_id: str
    title: str
    members: int
    retrieval_hits: int
    last_hit_at: Optional[str]
    hit_share: float          # hits normalised by member count


@dataclass
class DocumentStats:
    """What one document contributed to the graph.

    A registry rendering a table of documents needs these counts per row, so
    the batch form is the one that matters and this is deliberately a flat
    rollup rather than a nested structure.

    ``found`` distinguishes the two zero cases. A document that was indexed and
    yielded nothing extractable and a document that was never indexed at all
    both roll up to zeros, and a caller showing "0 entities" against a document
    that is simply absent is showing a different fact than it thinks.
    """
    doc_key: str
    found: bool = False
    chunks: int = 0
    chunk_bytes: int = 0
    entities_mentioned: int = 0
    entities_current: int = 0
    entities_dormant: int = 0
    relations: int = 0
    first_indexed_at: Optional[str] = None
    last_indexed_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_key": self.doc_key,
            "found": self.found,
            "chunks": self.chunks,
            "chunk_bytes": self.chunk_bytes,
            "entities_mentioned": self.entities_mentioned,
            "entities_current": self.entities_current,
            "entities_dormant": self.entities_dormant,
            "relations": self.relations,
            "first_indexed_at": self.first_indexed_at,
            "last_indexed_at": self.last_indexed_at,
        }


class ConceptClaim(BaseModel):
    """Evidence-backed claim synthesized for a Concept dossier."""

    claim: str = Field(..., description="Concrete factual takeaway grounded in linked evidence.")
    evidence_ids: List[str] = Field(
        default_factory=list,
        description="Entity or relation IDs backing this claim.",
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ConceptTension(BaseModel):
    """Explicit contradiction, negation, or opposing viewpoint under a Concept."""

    summary: str = Field(..., description="Short summary of the contradiction or tension.")
    supporting_ids: List[str] = Field(
        default_factory=list,
        description="IDs of supporting claims or entities.",
    )
    contradicting_ids: List[str] = Field(
        default_factory=list,
        description="IDs of contradicting or negated claims or entities.",
    )


class ConceptDossier(BaseModel):
    """Opt-in corpus-grounded synthesis for a Concept vertex."""

    summary: str = Field(default="", description="Corpus-grounded synthesis of this concept.")
    key_claims: List[ConceptClaim] = Field(default_factory=list)
    tensions: List[ConceptTension] = Field(default_factory=list)
    temporal_evolution: str = Field(
        default="",
        description="How facts or stance under this concept shifted across validity and supersession chains.",
    )
    attributes: Dict[str, Any] = Field(default_factory=dict)


class ConceptTelemetry(BaseModel):
    """Deterministic, zero-LLM-cost graph metrics computed from linked evidence."""

    entity_count: int = 0
    active_relation_count: int = 0
    negated_relation_count: int = 0
    superseded_relation_count: int = 0
    community_count: int = 0
    document_count: int = 0
    earliest_valid: Optional[str] = None
    latest_valid: Optional[str] = None
    salience: float = 0.0


class ConceptSlot(BaseModel):
    """Expected attribute or relation slot for instances of a Concept."""

    name: str = Field(..., description="Canonical slot name (e.g. auth_provider, causation, cfo).")
    predicates: List[str] = Field(
        default_factory=list,
        description="Relation predicates that fill this slot (e.g. ['uses_auth']).",
    )
    expected_range_concept: Optional[str] = Field(
        default=None,
        description="Optional Concept name that the slot target entity should belong to.",
    )
    required: bool = Field(
        default=False,
        description="Whether missing this slot on an instance should be reported as a required gap.",
    )
    cardinality: str = Field(
        default="single",
        description="Expected cardinality: 'single' or 'many'.",
    )
    origin: str = Field(default="induced", description="'seeded' or 'induced'.")
    description: str = Field(default="")


class Concept(BaseModel):
    """Three-layer semantic Concept node stored in the ``concepts`` vertex table."""

    id: Optional[str] = None
    name: str = Field(..., description="Canonical concept name.")
    aliases: List[str] = Field(default_factory=list)
    kind: str = Field(
        default="taxonomic",
        description="Semantic category (e.g. taxonomic, thematic, mechanism, risk, metric).",
    )
    definition: str = Field(
        default="",
        description="Domain definition independent of any single chunk.",
    )
    scope_in: str = Field(
        default="",
        description="Inclusion rules describing what qualifies under this concept.",
    )
    scope_out: str = Field(
        default="",
        description="Exclusion rules describing what does not qualify under this concept.",
    )
    origin: str = Field(
        default="seeded",
        description="Provenance of this concept: seeded, induced, or merged.",
    )
    locked: bool = Field(
        default=False,
        description="When True, induction never overwrites definition, scope, or kind.",
    )
    depth: int = 0
    dirty: bool = True
    synthesized_at: Optional[str] = None
    dormant_since: Optional[str] = None
    slots: List[ConceptSlot] = Field(default_factory=list)
    dossier: Optional[ConceptDossier] = None
    telemetry: ConceptTelemetry = Field(default_factory=ConceptTelemetry)
    space: Optional[str] = None


class ConceptLink(BaseModel):
    """Typed semantic edge connecting two Concepts (hierarchy or lateral association)."""

    source: str = Field(..., description="Source concept name or ID.")
    target: str = Field(..., description="Target concept name or ID.")
    relation_type: str = Field(
        ...,
        description="One of is_a, part_of (hierarchical DAG) or contrasts_with, depends_on, relates_to (lateral).",
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    rationale: str = Field(default="")
    origin: str = Field(default="seeded")


class ConceptGrounding(BaseModel):
    """Typed grounding edge attaching an entity, relation, or community to a Concept."""

    target_kind: str = Field(..., description="One of entity, relation, or community.")
    target_id: str = Field(..., description="ID of the base-graph vertex or relation edge.")
    concept: str = Field(..., description="Target concept name or ID.")
    relation_type: str = Field(
        ...,
        description="Typed grounding stance (e.g. instance_of, exemplifies, implements, supports, contradicts, covers).",
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    rationale: str = Field(default="")
    origin: str = Field(default="induced")


# ------------------------------------------------ Automatic Ontology Discovery


class PredicateSignature(BaseModel):
    """Domain, range, cardinality, and inverse signature for a relation predicate."""

    predicate: str = Field(..., description="Normalised snake_case predicate.")
    domain_concept: Optional[str] = Field(
        default=None, description="Expected Concept for the subject entity."
    )
    range_concept: Optional[str] = Field(
        default=None, description="Expected Concept for the object entity."
    )
    cardinality: str = Field(default="many", description="'single' or 'many'.")
    inverse_predicate: Optional[str] = Field(
        default=None, description="Optional inverse predicate (e.g. employs <-> employed_by)."
    )
    description: str = Field(default="")


class OntologySpec(BaseModel):
    """Versioned promoted ontology persisted in PostgreSQL via post-graph ``ontology_specs``."""

    version: int = 0
    updated_at: Optional[str] = None
    functional_predicates: List[str] = Field(default_factory=list)
    predicate_aliases: Dict[str, str] = Field(default_factory=dict)
    exclusive_predicate_groups: List[List[str]] = Field(default_factory=list)
    predicate_vocabulary: List[str] = Field(default_factory=list)
    predicate_signatures: Dict[str, PredicateSignature] = Field(default_factory=dict)
    disjoint_with: List[List[str]] = Field(default_factory=list)
    applied_proposals: List[Dict[str, Any]] = Field(default_factory=list)


class FunctionalPredicateProposal(BaseModel):
    predicate: str
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    support_count: int = 0
    fanout_ratio: float = 0.0
    evidence_basis: str = "statistical+llm"
    evidence_sample: List[str] = Field(default_factory=list)
    rationale: str = ""
    reconciliation_impact_count: int = 0
    risk_tier: str = "high"
    approved: bool = True


class PredicateAliasProposal(BaseModel):
    alias: str
    canonical: str
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    support_count: int = 0
    evidence_basis: str = "statistical+llm"
    evidence_sample: List[str] = Field(default_factory=list)
    rationale: str = ""
    risk_tier: str = "high"
    approved: bool = True


class ExclusiveGroupProposal(BaseModel):
    predicates: List[str]
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    support_count: int = 0
    evidence_basis: str = "statistical+llm"
    evidence_sample: List[str] = Field(default_factory=list)
    rationale: str = ""
    reconciliation_impact_count: int = 0
    risk_tier: str = "high"
    approved: bool = True


class PredicateSignatureProposal(BaseModel):
    signature: PredicateSignature
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    support_count: int = 0
    evidence_basis: str = "statistical+llm"
    evidence_sample: List[str] = Field(default_factory=list)
    rationale: str = ""
    risk_tier: str = "low"
    approved: bool = True


class ConceptMergeProposal(BaseModel):
    source_concept: str
    target_concept: str
    jaccard_overlap: float = 0.0
    cosine_similarity: float = 0.0
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    support_count: int = 0
    evidence_basis: str = "statistical+llm"
    rationale: str = ""
    risk_tier: str = "medium"
    approved: bool = True


class SubConceptProposal(BaseModel):
    name: str
    definition: str = ""
    scope_in: str = ""
    scope_out: str = ""
    relation_to_parent: str = "is_a"
    member_entity_ids: List[str] = Field(default_factory=list)
    member_relation_ids: List[str] = Field(default_factory=list)


class ConceptSplitProposal(BaseModel):
    concept_name: str
    subconcepts: List[SubConceptProposal] = Field(default_factory=list)
    dispersion: float = 0.0
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    support_count: int = 0
    evidence_basis: str = "statistical+llm"
    rationale: str = ""
    risk_tier: str = "medium"
    approved: bool = True


class DisjointnessProposal(BaseModel):
    concept_a: str
    concept_b: str
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    support_count: int = 0
    evidence_basis: str = "statistical+llm"
    rationale: str = ""
    risk_tier: str = "low"
    approved: bool = True


class SlotProposal(BaseModel):
    concept_name: str
    slot: ConceptSlot
    fill_rate: float = 0.0
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    support_count: int = 0
    evidence_basis: str = "statistical+llm"
    rationale: str = ""
    risk_tier: str = "low"
    approved: bool = True


class ReconciliationPreview(BaseModel):
    """Dry-run impact report showing how many existing relations would be superseded."""

    functional_edges_to_supersede: int = 0
    exclusive_edges_to_supersede: int = 0
    details: List[Dict[str, Any]] = Field(default_factory=list)


class OntologyProposal(BaseModel):
    """Auditable, inspectable ontology discovery proposal returned by ``discover_ontology()``."""

    space: str
    concept_scope: str = "space"
    generated_at: str = ""
    base_version: int = 0
    functional_predicates: List[FunctionalPredicateProposal] = Field(default_factory=list)
    predicate_aliases: List[PredicateAliasProposal] = Field(default_factory=list)
    exclusive_groups: List[ExclusiveGroupProposal] = Field(default_factory=list)
    predicate_signatures: List[PredicateSignatureProposal] = Field(default_factory=list)
    predicate_vocabulary: List[str] = Field(default_factory=list)
    concept_merges: List[ConceptMergeProposal] = Field(default_factory=list)
    concept_splits: List[ConceptSplitProposal] = Field(default_factory=list)
    disjointness: List[DisjointnessProposal] = Field(default_factory=list)
    slots: List[SlotProposal] = Field(default_factory=list)
    reconciliation_preview: ReconciliationPreview = Field(default_factory=ReconciliationPreview)
    stats: Dict[str, Any] = Field(default_factory=dict)


class SlotGap(BaseModel):
    gap_kind: str  # "instance" | "concept"
    concept_name: str
    slot_name: str
    required: bool = False
    entity_id: Optional[str] = None
    entity_name: Optional[str] = None
    expected_predicates: List[str] = Field(default_factory=list)
    expected_range_concept: Optional[str] = None
    severity: str = "medium"


class SignatureViolation(BaseModel):
    relation_id: str
    subject_name: str
    predicate: str
    object_name: str
    expected_domain: Optional[str] = None
    actual_subject_concepts: List[str] = Field(default_factory=list)
    expected_range: Optional[str] = None
    actual_object_concepts: List[str] = Field(default_factory=list)
    reason: str = ""


class DisjointnessViolation(BaseModel):
    entity_id: str
    entity_name: str
    concept_a: str
    concept_b: str
    rationale: str = ""


class AuditFinding(BaseModel):
    category: str
    severity: str = "medium"
    summary: str
    affected_ids: List[str] = Field(default_factory=list)
    follow_up_question: str = ""
    remediation: str = ""


class OntologyCoverageSummary(BaseModel):
    total_active_entities: int = 0
    grounded_entities: int = 0
    entity_grounding_rate: float = 0.0
    total_active_relations: int = 0
    signature_checked_relations: int = 0
    signature_compliant_relations: int = 0
    signature_compliance_rate: float = 1.0
    required_slot_checks: int = 0
    required_slot_filled: int = 0
    required_slot_fill_rate: float = 1.0
    completeness_score: float = 0.0


class OntologyAuditReport(BaseModel):
    space: str
    concept_scope: str = "space"
    ontology_version: int = 0
    audited_at: str = ""
    slot_gaps: List[SlotGap] = Field(default_factory=list)
    signature_violations: List[SignatureViolation] = Field(default_factory=list)
    disjointness_violations: List[DisjointnessViolation] = Field(default_factory=list)
    coverage: OntologyCoverageSummary = Field(default_factory=OntologyCoverageSummary)
    llm_findings: List[AuditFinding] = Field(default_factory=list)
    llm_false_positive_notes: List[str] = Field(default_factory=list)
    follow_up_questions: List[str] = Field(default_factory=list)
    llm_analyzed: bool = False
