import os
import time
from pinecone import Pinecone, ServerlessSpec


def init_index():
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index_name = os.environ.get("PINECONE_INDEX_NAME", "multimodal-embeddings")
    dimensions = int(os.environ.get("EMBEDDING_DIMENSIONS", "3072"))
    cloud = os.environ.get("PINECONE_CLOUD", "aws")
    region = os.environ.get("PINECONE_REGION", "us-east-1")

    existing = [idx["name"] for idx in pc.list_indexes()]
    if index_name not in existing:
        print(f"Creating Pinecone index '{index_name}' ({dimensions}d, cosine)...")
        pc.create_index(
            name=index_name,
            dimension=dimensions,
            metric="cosine",
            spec=ServerlessSpec(cloud=cloud, region=region),
        )
        # Wait until index is ready
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(1)
        print("Index ready.")
    else:
        print(f"Index '{index_name}' already exists.")

    return pc.Index(index_name)


def upsert(index, vectors: list[tuple], namespace: str):
    """Upsert in batches of 100. vectors: list of (id, embedding, metadata)."""
    batch_size = 100
    records = [{"id": v[0], "values": v[1], "metadata": v[2]} for v in vectors]
    for i in range(0, len(records), batch_size):
        index.upsert(vectors=records[i : i + batch_size], namespace=namespace)


def query(index, embedding: list[float], top_k: int, namespace: str) -> list[dict]:
    result = index.query(
        vector=embedding,
        top_k=top_k,
        include_metadata=True,
        namespace=namespace,
    )
    return [
        {"id": m["id"], "score": m["score"], "metadata": m.get("metadata", {})}
        for m in result.get("matches", [])
    ]
