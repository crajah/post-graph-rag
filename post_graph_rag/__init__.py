"""post-graph-rag: Graph RAG library using post-graph and pgvector on PostgreSQL."""

from post_graph_rag.chunking import Chunker, make_paragraph_chunker, paragraph_chunker
from post_graph_rag.communities import (
    CommunityDetector,
    default_detector,
    group_by_community,
    label_propagation,
)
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
    CommunityCoverage,
    DocumentContext,
    DocumentMetadata,
    DocumentStats,
    KeywordResult,
    QueryParam,
)
from post_graph_rag.reporting import CommunityReport, CommunityReporter, Finding
from post_graph_rag.retention import RetentionReport

__version__ = "1.22.0"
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
