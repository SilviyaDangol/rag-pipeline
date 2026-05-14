from fastapi import APIRouter, HTTPException
from app.models.schemas import RerankRequest, RerankResponse
from app.services.retrieval import retrieve
from app.services.reranker import rerank

router = APIRouter()


@router.post("/", response_model=RerankResponse)
async def rerank_chunks(request: RerankRequest):
    """
    Two-stage retrieval:
    1. Fetch `rerank_top_n` candidates from Pinecone (fast vector search)
    2. Rerank with a cross-encoder (slow but precise)
    3. Return top `top_k` results

    Falls back to vector-score ordering if sentence-transformers is not installed.
    """
    try:
        # Stage 1: broad retrieval
        candidates = await retrieve(
            query=request.query,
            top_k=request.rerank_top_n,
            namespace=request.namespace,
            filters=request.filters,
        )

        # Stage 2: cross-encoder rerank
        reranked, was_reranked = rerank(query=request.query, chunks=candidates)

        # Return only top_k
        final = reranked[: request.top_k]

        return RerankResponse(
            query=request.query,
            results=final,
            total_results=len(final),
            reranked=was_reranked,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
