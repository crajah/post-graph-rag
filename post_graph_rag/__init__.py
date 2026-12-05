"""post-graph-rag: Graph RAG library using post-graph and pgvector on PostgreSQL."""

from post_graph_rag.chunking import Chunker, make_paragraph_chunker, paragraph_chunker
from post_graph_rag.communities import (
    CommunityDetector,
    default_detector,
    group_by_community,
    label_propagation,
)
from post_graph_rag.concepts import ConceptBuilder, cluster_by_embedding, concept_embed_text
from post_graph_rag.config import RAGConfig
from post_graph_rag.deltas import CorpusDelta
from post_graph_rag.engine import GraphRAG
from post_graph_rag.errors import (
    EmbeddingError,
    ExtractionError,
    LLMError,
    RAGError,
    SchemaError,
)
from post_graph_rag.extractor import (
    Entity,
    ExtractionResult,
    GraphExtractor,
    Triple,
    normalise_predicate,
)
from post_graph_rag.graph_store import RAGGraphStore
from post_graph_rag.llm import LLMService, RagLlmUsageCallback, RagLlmUsageEvent
from post_graph_rag.models import (
    COMMUNITY_CONCEPT_RELATIONS,
    CONCEPT_ASSOCIATION_RELATIONS,
    CONCEPT_HIERARCHY_RELATIONS,
    CONCEPT_REALM_SPACE,
    ENTITY_CONCEPT_RELATIONS,
    RELATION_CONCEPT_RELATIONS,
    CommunityCoverage,
    Concept,
    ConceptClaim,
    ConceptDossier,
    ConceptGrounding,
    ConceptLink,
    ConceptTelemetry,
    ConceptTension,
    DocumentContext,
    DocumentMetadata,
    DocumentStats,
    KeywordResult,
    QueryParam,
)
from post_graph_rag.reporting import CommunityReport, CommunityReporter, Finding
from post_graph_rag.retention import RetentionReport

__version__ = "1.23.0"
__all__ = [
    "CorpusDelta",
    "RetentionReport",
    "CommunityCoverage",
    "RAGConfig",
    "RAGError",
    "SchemaError",
    "EmbeddingError",
    "LLMError",
    "ExtractionError",
    "DocumentContext",
    "DocumentMetadata",
    "DocumentStats",
    "QueryParam",
    "KeywordResult",
    "Chunker",
    "paragraph_chunker",
    "make_paragraph_chunker",
    "CommunityDetector",
    "default_detector",
    "label_propagation",
    "group_by_community",
    "CommunityReport",
    "CommunityReporter",
    "Finding",
    "Concept",
    "ConceptClaim",
    "ConceptTension",
    "ConceptDossier",
    "ConceptTelemetry",
    "ConceptLink",
    "ConceptGrounding",
    "ConceptBuilder",
    "concept_embed_text",
    "cluster_by_embedding",
    "CONCEPT_HIERARCHY_RELATIONS",
    "CONCEPT_ASSOCIATION_RELATIONS",
    "ENTITY_CONCEPT_RELATIONS",
    "RELATION_CONCEPT_RELATIONS",
    "COMMUNITY_CONCEPT_RELATIONS",
    "CONCEPT_REALM_SPACE",
    "LLMService",
    "RagLlmUsageEvent",
    "RagLlmUsageCallback",
    "GraphExtractor",
    "Entity",
    "Triple",
    "ExtractionResult",
    "normalise_predicate",
    "RAGGraphStore",
    "GraphRAG"
]
