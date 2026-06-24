"""
Drop your files into the assets/ folders, then run:
    python ingest_content.py

Supported:
  assets/text/    → .txt, .md files  (chunked automatically)
  assets/images/  → .png, .jpg, .jpeg
  assets/videos/  → .mp4, .mov       (auto-split if >120s)

After ingestion, run searches or RAG:
  python search.py "your question here"
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from src.embedder import Embedder
from src import pinecone_client as pc_ops
from src.ingest.text_ingest import ingest_text
from src.ingest.image_ingest import ingest_image
from src.ingest.video_ingest import ingest_video

TEXT_EXTS = {".txt", ".md"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
VIDEO_EXTS = {".mp4", ".mov"}

ASSETS = Path(__file__).parent / "assets"


def main():
    required = ["GEMINI_API_KEY", "PINECONE_API_KEY"]
    missing = [k for k in required if not os.environ.get(k) or "your_" in os.environ.get(k, "")]
    if missing:
        print("ERROR: Missing API keys in .env:", ", ".join(missing))
        sys.exit(1)

    embedder = Embedder()
    index = pc_ops.init_index()

    total = 0

    # ── Text ────────────────────────────────────────────────────────────────
    text_dir = ASSETS / "text"
    text_files = [f for f in text_dir.iterdir() if f.suffix.lower() in TEXT_EXTS]
    if text_files:
        print(f"\n── Text ({len(text_files)} file(s)) ──")
        for path in sorted(text_files):
            content = path.read_text(encoding="utf-8")
            n = ingest_text(index, embedder, content, source_id=path.stem)
            total += n
    else:
        print("\n── Text: no .txt/.md files found in assets/text/")

    # ── Images ──────────────────────────────────────────────────────────────
    image_dir = ASSETS / "images"
    image_files = [f for f in image_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS]
    if image_files:
        print(f"\n── Images ({len(image_files)} file(s)) ──")
        for path in sorted(image_files):
            # Use filename (no ext) as description fallback; user can edit this dict
            custom_descriptions = {}  # e.g. {"my_photo": "A sunset over the ocean"}
            desc = custom_descriptions.get(path.stem, "")
            ingest_image(index, embedder, str(path), image_id=path.stem, description=desc)
            total += 1
    else:
        print("\n── Images: no .png/.jpg files found in assets/images/")

    # ── Videos ──────────────────────────────────────────────────────────────
    video_dir = ASSETS / "videos"
    video_files = [f for f in video_dir.iterdir() if f.suffix.lower() in VIDEO_EXTS]
    if video_files:
        print(f"\n── Videos ({len(video_files)} file(s)) ──")
        for path in sorted(video_files):
            n = ingest_video(index, embedder, str(path), video_id=path.stem)
            total += n
    else:
        print("\n── Videos: no .mp4/.mov files found in assets/videos/")

    print(f"\n✓ Done — {total} vector(s) upserted to Pinecone.")
    print("  Run: python search.py \"your question here\"")


if __name__ == "__main__":
    main()
