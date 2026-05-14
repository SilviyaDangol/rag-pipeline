import logging
from typing import Any

from app.services.embedder import embed_query
from app.core.pinecone_client import get_index
from app.models.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


async def retrieve(
    query: str,
    top_k: int = 5,
    namespace: str = "default",
    filters: dict[str, Any] | None = None,
    similarity_threshold: float = 0.0,
) -> list[RetrievedChunk]:
    """
    1. Embed query
    2. Pinecone similarity search
    3. Filter by similarity threshold
    4. Return ranked RetrievedChunk list
    """
    logger.info(f"Retrieving top_k={top_k} for query: {query[:80]}")

    vector = await embed_query(query)
    index = get_index()

    query_kwargs: dict[str, Any] = {
        "vector": vector,
        "top_k": top_k,
        "namespace": namespace,
        "include_metadata": True,
    }
    if filters:
        query_kwargs["filter"] = filters

    response = index.query(**query_kwargs)

    results: list[RetrievedChunk] = []
    for match in response.get("matches", []):
        score = round(match["score"], 4)
        if score < similarity_threshold:
            continue
        meta = match.get("metadata", {})
        results.append(
            RetrievedChunk(
                chunk_id=match["id"],
                document_id=meta.get("document_id", "unknown"),
                text=meta.get("text", ""),
                score=score,
                metadata={k: v for k, v in meta.items() if k not in ("text", "document_id")},
            )
        )

    logger.info(f"Returned {len(results)} results after threshold filter.")
    return results
