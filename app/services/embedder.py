from openai import AsyncOpenAI
from app.core.config import settings


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts — used by ingestion."""
    BATCH_SIZE = 100
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        async with AsyncOpenAI(api_key=settings.OPENAI_API_KEY) as client:
            response = await client.embeddings.create(
                model=settings.EMBEDDING_MODEL,
                input=batch,
            )
        all_embeddings.extend(item.embedding for item in response.data)

    return all_embeddings


async def embed_query(query: str) -> list[float]:
    """Embed a single query — used by retrieval."""
    results = await embed_texts([query])
    return results[0]