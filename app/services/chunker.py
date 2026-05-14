from dataclasses import dataclass
from app.core.config import settings


@dataclass
class Chunk:
    text: str
    chunk_index: int
    start_char: int
    end_char: int


def chunk_text(
    text: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> list[Chunk]:
    """
    Split text into overlapping chunks by character count.
    Tries to split on sentence/paragraph boundaries when possible.
    """
    chunk_size = chunk_size or settings.CHUNK_SIZE
    chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

    if not text.strip():
        return []

    # Prefer splitting on paragraph or sentence boundaries
    sentences = _split_into_sentences(text)

    chunks: list[Chunk] = []
    current_chunk: list[str] = []
    current_len = 0
    char_offset = 0
    chunk_index = 0

    for sentence in sentences:
        sentence_len = len(sentence)

        # If adding this sentence exceeds chunk_size, flush current chunk
        if current_len + sentence_len > chunk_size and current_chunk:
            chunk_text_str = " ".join(current_chunk)
            chunks.append(
                Chunk(
                    text=chunk_text_str,
                    chunk_index=chunk_index,
                    start_char=char_offset,
                    end_char=char_offset + len(chunk_text_str),
                )
            )
            chunk_index += 1

            # Keep overlap: retain last few sentences to maintain context
            overlap_sentences: list[str] = []
            overlap_len = 0
            for s in reversed(current_chunk):
                if overlap_len + len(s) <= chunk_overlap:
                    overlap_sentences.insert(0, s)
                    overlap_len += len(s) + 1
                else:
                    break

            current_chunk = overlap_sentences
            current_len = overlap_len
            char_offset += len(chunk_text_str) - overlap_len

        current_chunk.append(sentence)
        current_len += sentence_len + 1  # +1 for space

    # Flush remaining
    if current_chunk:
        chunk_text_str = " ".join(current_chunk)
        chunks.append(
            Chunk(
                text=chunk_text_str,
                chunk_index=chunk_index,
                start_char=char_offset,
                end_char=char_offset + len(chunk_text_str),
            )
        )

    return chunks


def _split_into_sentences(text: str) -> list[str]:
    """Naive sentence splitter. Replace with spaCy/NLTK for production."""
    import re
    # Split on ., !, ? followed by whitespace or end
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    # Filter empty
    return [p.strip() for p in parts if p.strip()]
