import uuid
import logging
from typing import Any

from app.services.chunker import chunk_text, Chunk
from app.services.embedder import embed_texts
from app.core.pinecone_client import get_index

logger = logging.getLogger(__name__)

UPSERT_BATCH_SIZE = 100

import re

def clean_text(text: str) -> str:
    # Collapse multiple newlines into one space
    text = re.sub(r'\n+', ' ', text)
    # Collapse multiple spaces
    text = re.sub(r' +', ' ', text)
    return text.strip()

async def ingest_document(
    text: str,
    metadata: dict[str, Any],
    document_id: str | None = None,
    namespace: str = "default",
) -> tuple[str, int]:
    """
    Full ingestion pipeline:
      1. Chunk text
      2. Embed each chunk
      3. Upsert vectors to Pinecone

    Returns (document_id, chunks_ingested).
    """
    doc_id = document_id or str(uuid.uuid4())
    logger.info(f"Starting ingestion for document: {doc_id}")
    text = clean_text(text)  # add this line
    # Step 1: Chunk
    chunks: list[Chunk] = chunk_text(text)
    if not chunks:
        raise ValueError("No chunks produced from the provided text.")

    logger.info(f"Produced {len(chunks)} chunks for document {doc_id}")

    # Step 2: Embed
    chunk_texts = [c.text for c in chunks]
    embeddings = await embed_texts(chunk_texts)

    # Step 3: Build Pinecone vectors
    vectors = []
    for chunk, embedding in zip(chunks, embeddings):
        chunk_id = f"{doc_id}__chunk__{chunk.chunk_index}"
        vector_metadata = {
            **metadata,
            "document_id": doc_id,
            "chunk_index": chunk.chunk_index,
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
            "text": chunk.text,  # store text in metadata for retrieval
        }
        vectors.append(
            {
                "id": chunk_id,
                "values": embedding,
                "metadata": vector_metadata,
            }
        )

    # Step 4: Upsert in batches
    index = get_index()
    for i in range(0, len(vectors), UPSERT_BATCH_SIZE):
        batch = vectors[i : i + UPSERT_BATCH_SIZE]
        index.upsert(vectors=batch, namespace=namespace)
        logger.debug(f"Upserted batch {i // UPSERT_BATCH_SIZE + 1}")

    logger.info(f"Document {doc_id} ingested with {len(chunks)} chunks.")
    return doc_id, len(chunks)


async def delete_document(document_id: str, namespace: str = "default") -> int:
    """
    Delete all chunks belonging to a document from Pinecone.
    Uses metadata filter to find and delete by document_id.
    Returns count of deleted vectors.
    """
    index = get_index()

    # Fetch IDs matching this document via metadata filter
    result = index.query(
        vector=[0.0] * 1536,  # dummy vector
        top_k=2,
        filter={"document_id": {"$eq": document_id}},
        namespace=namespace,
        include_metadata=False,
    )

    ids_to_delete = [match["id"] for match in result["matches"]]

    if ids_to_delete:
        index.delete(ids=ids_to_delete, namespace=namespace)
        logger.info(f"Deleted {len(ids_to_delete)} chunks for document {document_id}")

    return len(ids_to_delete)
