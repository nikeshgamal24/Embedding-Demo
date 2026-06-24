import os
from openai import OpenAI
from src.embedder import Embedder
from src import pinecone_client as pc_ops

NAMESPACES = ["text", "images", "videos"]


def retrieve(
    index,
    embedder: Embedder,
    query: str,
    top_k: int = 5,
    namespaces: list[str] | None = None,
) -> list[dict]:
    """Embed query as text, search each namespace, merge and re-rank by score."""
    if namespaces is None:
        namespaces = NAMESPACES

    query_embedding = embedder.embed_text(query)
    results = []
    for ns in namespaces:
        matches = pc_ops.query(index, query_embedding, top_k=top_k, namespace=ns)
        results.extend(matches)

    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:top_k]


def answer(index, embedder: Embedder, query: str, top_k: int = 5) -> str:
    """Retrieve relevant context then generate an answer via OpenRouter."""
    matches = retrieve(index, embedder, query, top_k=top_k)

    if not matches:
        return "No relevant content found in the database."

    context_lines = []
    for i, m in enumerate(matches, 1):
        meta = m["metadata"]
        modality = meta.get("modality", "unknown")
        score = round(m["score"], 4)
        if modality == "text":
            snippet = meta.get("snippet", "")
            context_lines.append(f"[{i}] (text, score={score}) {snippet}")
        elif modality == "image":
            desc = meta.get("description", "")
            fname = meta.get("filename", "")
            context_lines.append(f"[{i}] (image, score={score}) file={fname} desc={desc}")
        elif modality == "video":
            fname = meta.get("filename", "")
            start = meta.get("start_time", 0)
            end = meta.get("end_time", 0)
            context_lines.append(
                f"[{i}] (video, score={score}) file={fname} t={start:.1f}s-{end:.1f}s"
            )

    context = "\n".join(context_lines)
    prompt = (
        f"You are a helpful assistant. Use the retrieved context below to answer the question.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        f"Answer:"
    )

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
    )
    model = os.environ.get("OPENROUTER_MODEL", "anthropic/claude-sonnet-4-6")
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1024,
    )
    return response.choices[0].message.content
