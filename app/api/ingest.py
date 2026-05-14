import httpx
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
import io
from docx import Document
import fitz  # pymupdf


from app.models.schemas import (
    IngestTextRequest,
    IngestURLRequest,
    IngestResponse,
    DocumentStatus,
)
from app.services.ingestion import ingest_document

router = APIRouter()

def extract_text_from_docx(contents: bytes) -> str:
    """Extract full text from a .docx file using python-docx."""

    doc = Document(io.BytesIO(contents))
    return "\n\n".join(para.text for para in doc.paragraphs if para.text.strip())

@router.post("/text", response_model=IngestResponse)
async def ingest_text(request: IngestTextRequest):
    """Ingest raw text directly."""
    try:
        doc_id, chunks = await ingest_document(
            text=request.text,
            metadata=request.metadata,
            document_id=request.document_id,
            namespace=request.namespace,
        )
        return IngestResponse(
            document_id=doc_id,
            chunks_ingested=chunks,
            status=DocumentStatus.COMPLETED,
            message=f"Successfully ingested {chunks} chunks.",
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@router.post("/url", response_model=IngestResponse)
async def ingest_url(request: IngestURLRequest):
    """Fetch a URL and ingest its text content."""
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(request.url)
            response.raise_for_status()
            text = response.text

        # Strip basic HTML tags if HTML content
        if "text/html" in response.headers.get("content-type", ""):
            import re
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"\s+", " ", text).strip()

        metadata = {**request.metadata, "source_url": request.url}
        doc_id, chunks = await ingest_document(
            text=text,
            metadata=metadata,
            namespace=request.namespace,
        )
        return IngestResponse(
            document_id=doc_id,
            chunks_ingested=chunks,
            status=DocumentStatus.COMPLETED,
            message=f"Ingested {chunks} chunks from {request.url}.",
        )
    except httpx.HTTPError as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch URL: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


def extract_text_from_pdf(contents: bytes) -> tuple[str, int]:
    """Extract full text from a PDF using PyMuPDF. Returns (text, page_count)."""
    doc = fitz.open(stream=contents, filetype="pdf")
    pages = [page.get_text() for page in doc]
    return "\n\n".join(pages), len(pages)


@router.post("/file", response_model=IngestResponse)
async def ingest_file(
    file: UploadFile = File(...),
    namespace: str = Form("default"),
):
    """
    Upload and ingest a file. Supported types:
    - **text/plain** (.txt)
    - **text/markdown** (.md)
    - **application/pdf** (.pdf)
    - **docx files (.docx)**
    """
    ALLOWED_TYPES = {
        "text/plain",
        "text/markdown",
        "application/pdf",
        "application/x-pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",  # ← add this
    }

    content_type = file.content_type or ""

    # Some clients send PDFs with a generic binary type — check extension too
    is_pdf = "pdf" in content_type or (file.filename or "").lower().endswith(".pdf")
    is_docx = "wordprocessingml" in content_type or (file.filename or "").lower().endswith(".docx")  # ← add this

    if content_type not in ALLOWED_TYPES and not is_pdf and not is_docx:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: '{content_type}'. Accepted: .txt, .md, .pdf",
        )

    try:
        contents = await file.read()
        extra_metadata: dict = {}

        if is_pdf:
            text, page_count = extract_text_from_pdf(contents)
            extra_metadata["page_count"] = page_count
        elif is_docx:
            text = extract_text_from_docx(contents)
        else:
            try:
                text = contents.decode("utf-8")
            except UnicodeDecodeError:
                raise HTTPException(status_code=400, detail="Text file must be UTF-8 encoded.")

        if not text.strip():
            raise HTTPException(status_code=422, detail="No text could be extracted from the file.")

        metadata = {
            "filename": file.filename,
            "content_type": content_type,
            **extra_metadata,
        }
        doc_id, chunks = await ingest_document(
            text=text,
            metadata=metadata,
            namespace=namespace,
        )
        return IngestResponse(
            document_id=doc_id,
            chunks_ingested=chunks,
            status=DocumentStatus.COMPLETED,
            message=f"Ingested '{file.filename}' as {chunks} chunks.",
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")
