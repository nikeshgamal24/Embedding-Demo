import os
from PIL import Image
from src.embedder import Embedder
from src import pinecone_client as pc_ops

NAMESPACE = "images"
SUPPORTED = {".png", ".jpg", ".jpeg"}


def ingest_image(
    index,
    embedder: Embedder,
    path: str,
    image_id: str | None = None,
    description: str = "",
    extra_metadata: dict | None = None,
) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported image format '{ext}'. Use PNG or JPEG.")

    # Validate the image is readable
    with Image.open(path) as img:
        img.verify()

    vid = image_id or os.path.basename(path)
    embedding = embedder.embed_image(path, description=description)
    metadata = {
        "source": path,
        "modality": "image",
        "description": description,
        "filename": os.path.basename(path),
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    pc_ops.upsert(index, [(vid, embedding, metadata)], NAMESPACE)
    print(f"[image] Ingested '{os.path.basename(path)}' as '{vid}'")
    return vid
