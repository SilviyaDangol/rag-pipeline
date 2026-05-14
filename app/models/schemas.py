from pydantic import BaseModel, Field
from typing import Any
from enum import Enum




class DocumentStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    score: float
    metadata: dict[str, Any] = {}


#  Ingestion

class IngestTextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw text to ingest")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Optional metadata")
    document_id: str | None = Field(None, description="Optional stable document ID")
    namespace: str = Field("default", description="Pinecone namespace")


class IngestURLRequest(BaseModel):
    url: str = Field(..., description="URL to scrape and ingest")
    metadata: dict[str, Any] = Field(default_factory=dict)
    namespace: str = Field("default")


class IngestResponse(BaseModel):
    document_id: str
    chunks_ingested: int
    status: DocumentStatus
    message: str


# Query

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural language query")
    top_k: int = Field(5, ge=1, le=20, description="Number of results to return")
    namespace: str = Field("default", description="Pinecone namespace to search")
    filters: dict[str, Any] | None = Field(None, description="Metadata filters")
    include_metadata: bool = Field(True)


class ChunkResult(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    score: float
    metadata: dict[str, Any]


class QueryResponse(BaseModel):
    query: str
    results: list[ChunkResult]
    total_results: int


# Documents

class DocumentInfo(BaseModel):
    document_id: str
    namespace: str
    chunk_count: int
    metadata: dict[str, Any]


class DeleteDocumentResponse(BaseModel):
    document_id: str
    deleted_chunks: int
    status: str


#  Retrieve

class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=50)
    namespace: str = Field("default")
    filters: dict[str, Any] | None = Field(None, description="Pinecone metadata filters")
    similarity_threshold: float = Field(0.0, ge=0.0, le=1.0, description="Min score cutoff")


class RetrieveResponse(BaseModel):
    query: str
    results: list[RetrievedChunk]
    total_results: int


#Rerank

class RerankRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=50)
    rerank_top_n: int = Field(
        20,
        ge=1,
        le=100,
        description="How many candidates to fetch from Pinecone before reranking",
    )
    namespace: str = Field("default")
    filters: dict[str, Any] | None = None


class RerankResponse(BaseModel):
    query: str
    results: list[RetrievedChunk]
    total_results: int
    reranked: bool