"""Data models for post-graph-rag including DocumentMetadata, QueryParam, KeywordResult, and Concept types."""
import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

CONCEPT_HIERARCHY_RELATIONS = ("is_a", "part_of")
CONCEPT_ASSOCIATION_RELATIONS = ("contrasts_with", "depends_on", "relates_to")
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
