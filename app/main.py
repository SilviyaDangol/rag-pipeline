from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.api import ingest, documents, retrieve, rerank
from app.core.pinecone_client import init_pinecone


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_pinecone()
    yield


app = FastAPI(
    title="RAG Pipeline",
    description="Ingestion + Retrieval in one service.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ingest.router,    prefix="/api/v1/ingest",     tags=["Ingestion"])
app.include_router(documents.router, prefix="/api/v1/documents",  tags=["Documents"])
app.include_router(retrieve.router,  prefix="/api/v1/retrieve",   tags=["Retrieve"])
app.include_router(rerank.router,    prefix="/api/v1/rerank",     tags=["Rerank"])


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "RAG Pipeline"}