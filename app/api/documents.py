from fastapi import APIRouter, HTTPException
from app.models.schemas import DeleteDocumentResponse
from app.services.ingestion import delete_document
from app.core.pinecone_client import get_index

router = APIRouter()


@router.delete("/{document_id}", response_model=DeleteDocumentResponse)
async def delete_document_endpoint(document_id: str, namespace: str = "default"):
    """Delete all chunks belonging to a document."""
    try:
        deleted = await delete_document(document_id=document_id, namespace=namespace)
        if deleted == 0:
            raise HTTPException(
                status_code=404,
                detail=f"No chunks found for document_id='{document_id}' in namespace='{namespace}'",
            )
        return DeleteDocumentResponse(
            document_id=document_id,
            deleted_chunks=deleted,
            status="deleted",
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


