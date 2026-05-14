from fastapi import APIRouter, HTTPException
from app.models.schemas import RetrieveRequest, RetrieveResponse
from app.services.retrieval import retrieve

router = APIRouter()


@router.post("/", response_model=RetrieveResponse)
async def retrieve_chunks(request: RetrieveRequest):
    """
    Embed a query and return the top-k most similar chunks from Pinecone.
    """
    try:
        results = await retrieve(
            query=request.query,
            top_k=request.top_k,
            namespace=request.namespace,
            filters=request.filters,
            similarity_threshold=request.similarity_threshold,
        )
        return RetrieveResponse(
            query=request.query,
            results=results,
            total_results=len(results),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
