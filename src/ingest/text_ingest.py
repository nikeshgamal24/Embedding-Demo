import uuid
from src.embedder import Embedder
from src import pinecone_client as pc_ops

NAMESPACE = "text"
# ~4 chars per token; chunk at 800 tokens with 100-token overlap
CHUNK_CHARS = 3200
OVERLAP_CHARS = 400


def _chunk(text: str) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_CHARS
        chunks.append(text[start:end])
        start += CHUNK_CHARS - OVERLAP_CHARS
    return chunks


def ingest_text(
    index,
    embedder: Embedder,
    content: str,
    source_id: str,
    extra_metadata: dict | None = None,
) -> int:
    chunks = _chunk(content)
    vectors = []
    for i, chunk in enumerate(chunks):
        embedding = embedder.embed_text(chunk)
        vid = f"{source_id}_chunk_{i}"
        metadata = {
            "source": source_id,
            "chunk_index": i,
            "modality": "text",
            "snippet": chunk[:200],
        }
        if extra_metadata:
            metadata.update(extra_metadata)
        vectors.append((vid, embedding, metadata))

    pc_ops.upsert(index, vectors, NAMESPACE)
    print(f"[text] Ingested {len(vectors)} chunk(s) from '{source_id}'")
    return len(vectors)
