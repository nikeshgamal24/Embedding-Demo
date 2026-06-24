"""
Search and RAG over your ingested content.

Usage:
    python search.py "What is the main topic of my documents?"
    python search.py "Show me images of mountains" --top-k 5 --no-rag
"""

import os
import sys
import argparse
from dotenv import load_dotenv

load_dotenv()

from src.embedder import Embedder
from src import pinecone_client as pc_ops
from src import rag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", help="Your search query")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results (default: 5)")
    parser.add_argument("--no-rag", action="store_true", help="Skip RAG, show raw matches only")
    parser.add_argument(
        "--namespace",
        choices=["text", "images", "videos", "all"],
        default="all",
        help="Limit search to one modality (default: all)",
    )
    args = parser.parse_args()

    required = ["GEMINI_API_KEY", "PINECONE_API_KEY"]
    missing = [k for k in required if not os.environ.get(k) or "your_" in os.environ.get(k, "")]
    if missing:
        print("ERROR: Missing API keys in .env:", ", ".join(missing))
        sys.exit(1)

    embedder = Embedder()
    index = pc_ops.init_index()

    namespaces = ["text", "images", "videos"] if args.namespace == "all" else [args.namespace]

    print(f'\nQuery: "{args.query}"')
    print(f"Namespaces: {namespaces}  |  top_k: {args.top_k}\n")

    matches = rag.retrieve(index, embedder, args.query, top_k=args.top_k, namespaces=namespaces)

    if not matches:
        print("No results found. Have you run ingest_content.py yet?")
        sys.exit(0)

    print("── Top matches ──────────────────────────────────────────")
    for i, m in enumerate(matches, 1):
        meta = m["metadata"]
        modality = meta.get("modality", "?")
        score = m["score"]
        if modality == "text":
            detail = meta.get("snippet", "")[:100]
        elif modality == "image":
            detail = f"{meta.get('filename', '')}  |  {meta.get('description', '')}"
        elif modality == "video":
            detail = f"{meta.get('filename', '')}  t={meta.get('start_time', 0):.1f}s–{meta.get('end_time', 0):.1f}s"
        else:
            detail = str(meta)
        print(f"  [{i}] {modality:<6}  score={score:.4f}  {detail}")

    if not args.no_rag and os.environ.get("OPENROUTER_API_KEY"):
        print("\n── RAG answer ───────────────────────────────────────────")
        answer = rag.answer(index, embedder, args.query, top_k=args.top_k)
        print(answer)


if __name__ == "__main__":
    main()
