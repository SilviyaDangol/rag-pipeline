from pinecone import Pinecone
from app.core.config import settings
from app.models.schemas import RetrievedChunk

_pc: Pinecone | None = None


def get_pinecone_client() -> Pinecone:
    global _pc
    if _pc is None:
        _pc = Pinecone(api_key=settings.PINECONE_API_KEY)
    return _pc


def rerank(query: str, chunks: list[RetrievedChunk]) -> tuple[list[RetrievedChunk], bool]:
    if not chunks:
        return chunks, False

    pc = get_pinecone_client()

    # Pinecone rerank expects plain text documents
    documents = [{"id": chunk.chunk_id, "text": chunk.text} for chunk in chunks]

    result = pc.inference.rerank(
        model="bge-reranker-v2-m3",  # or "cohere-rerank-3.5"
        query=query,
        documents=documents,
        top_n=len(chunks),
        return_documents=True,  # we already have the text, just need scores
    )

    # Map scores back onto our chunks by id
    chunk_map = {chunk.chunk_id: chunk for chunk in chunks}
    reranked: list[RetrievedChunk] = []

    for item in result.data:
        chunk = chunk_map[item.document["id"]]
        chunk.score = round(item.score, 4)
        reranked.append(chunk)

    return reranked, True