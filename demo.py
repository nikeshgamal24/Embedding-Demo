"""
End-to-end demo: ingest text + image + video → Pinecone → semantic search + RAG answer.

Usage:
    pip install -r requirements.txt
    # Fill in your API keys in .env
    python demo.py
"""

import os
import sys
import urllib.request
import tempfile
from dotenv import load_dotenv

load_dotenv()

from src.embedder import Embedder
from src import pinecone_client as pc_ops
from src.ingest.text_ingest import ingest_text
from src.ingest.image_ingest import ingest_image
from src.ingest.video_ingest import ingest_video
from src import rag

# ---------------------------------------------------------------------------
# Sample content
# ---------------------------------------------------------------------------

SAMPLE_TEXT = """
Gemini Embedding 2 is Google's first multimodal embedding model available via the Gemini API.
It supports text (up to 8,192 tokens), images (PNG and JPEG), audio, video (up to 120 seconds),
and documents. Unlike its predecessor, it creates a single aggregated embedding across multiple
inputs and uses prompt-based task instructions instead of a task_type parameter.

Pinecone is a managed vector database that lets you store, index, and search high-dimensional
embeddings at scale. Combined with multimodal embeddings, it enables semantic search across
different content types — text, images, and video — in a unified index using cosine similarity.

OpenRouter provides a unified API for accessing large language models from many providers,
using an OpenAI-compatible interface. This makes it easy to swap models without changing code.
"""

# Public domain sample image (1×1 px placeholder if download fails)
SAMPLE_IMAGE_URL = "https://upload.wikimedia.org/wikipedia/commons/thumb/1/1e/Stonehenge.jpg/320px-Stonehenge.jpg"
SAMPLE_IMAGE_DESC = "Stonehenge, an ancient prehistoric stone monument in Wiltshire, England"


def download_sample_image(dest_path: str) -> bool:
    try:
        print(f"  Downloading sample image...")
        urllib.request.urlretrieve(SAMPLE_IMAGE_URL, dest_path)
        return True
    except Exception as e:
        print(f"  Could not download image ({e}). Creating 1px placeholder.")
        try:
            from PIL import Image
            img = Image.new("RGB", (64, 64), color=(100, 150, 200))
            img.save(dest_path, "JPEG")
            return True
        except Exception:
            return False


def create_sample_video(dest_path: str) -> bool:
    """Create a tiny 3-second solid-colour MP4 for demo purposes."""
    try:
        from moviepy.editor import ColorClip
        clip = ColorClip(size=(64, 64), color=[30, 80, 160], duration=3)
        clip.write_videofile(dest_path, fps=1, logger=None)
        return True
    except Exception as e:
        print(f"  Could not create sample video ({e}). Skipping video ingest.")
        return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Validate keys are set
    required = ["GEMINI_API_KEY", "PINECONE_API_KEY", "OPENROUTER_API_KEY"]
    missing = [k for k in required if not os.environ.get(k) or "your_" in os.environ.get(k, "")]
    if missing:
        print("ERROR: Fill in your API keys in .env before running:")
        for k in missing:
            print(f"  {k}")
        sys.exit(1)

    print("=" * 60)
    print("Gemini Embedding 2 + Pinecone Multimodal Demo")
    print("=" * 60)

    # Init shared clients
    print("\n[1/4] Initialising clients...")
    embedder = Embedder()
    index = pc_ops.init_index()

    # Ingest text
    print("\n[2/4] Ingesting content...")
    print("  → Text")
    ingest_text(index, embedder, SAMPLE_TEXT.strip(), source_id="gemini-pinecone-intro")

    # Ingest image
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp_img:
        img_path = tmp_img.name
    print("  → Image")
    if download_sample_image(img_path):
        ingest_image(
            index, embedder, img_path,
            image_id="stonehenge-sample",
            description=SAMPLE_IMAGE_DESC,
        )
    os.unlink(img_path)

    # Ingest video
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_vid:
        vid_path = tmp_vid.name
    print("  → Video")
    if create_sample_video(vid_path):
        ingest_video(index, embedder, vid_path, video_id="sample-clip")
    try:
        os.unlink(vid_path)
    except OSError:
        pass

    # Semantic search
    print("\n[3/4] Semantic search...")
    query = "What is Gemini Embedding 2 and what modalities does it support?"
    print(f"  Query: {query!r}")
    matches = rag.retrieve(index, embedder, query, top_k=3)
    for m in matches:
        meta = m["metadata"]
        print(f"  score={m['score']:.4f} | {meta.get('modality')} | {meta.get('snippet', meta.get('description', meta.get('filename', '')))[:80]}")

    # RAG answer
    print("\n[4/4] RAG answer via OpenRouter...")
    response = rag.answer(index, embedder, query, top_k=3)
    print(f"\n  Q: {query}")
    print(f"\n  A: {response}")

    print("\n" + "=" * 60)
    print("Done! Check app.pinecone.io to see your vectors.")
    print("=" * 60)


if __name__ == "__main__":
    main()
