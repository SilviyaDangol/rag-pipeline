from pinecone import Pinecone
from app.core.config import settings
import logging

logger = logging.getLogger(__name__)

_index = None


def init_pinecone():
    global _index
    pc = Pinecone(api_key=settings.PINECONE_API_KEY)
    _index = pc.Index(settings.PINECONE_INDEX_NAME)
    logger.info(f"Connected to Pinecone index: {settings.PINECONE_INDEX_NAME}")


def get_index():
    if _index is None:
        raise RuntimeError("Pinecone not initialized.")
    return _index
