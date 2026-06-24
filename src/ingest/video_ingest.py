import os
import tempfile
from src.embedder import Embedder
from src import pinecone_client as pc_ops

NAMESPACE = "videos"
MAX_CLIP_SECONDS = 118  # stay safely under the 120s limit


def _split_video(path: str, clip_duration: int) -> list[tuple[str, float, float]]:
    """Return list of (temp_clip_path, start_sec, end_sec). Caller must clean up."""
    try:
        from moviepy import VideoFileClip
    except ImportError:
        raise ImportError("Install moviepy: pip install moviepy")

    clips_info = []
    with VideoFileClip(path) as video:
        total = video.duration
        start = 0.0
        idx = 0
        while start < total:
            end = min(start + clip_duration, total)
            tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
            tmp.close()
            clip = video.subclipped(start, end)
            clip.write_videofile(tmp.name, logger=None)
            clips_info.append((tmp.name, start, end))
            start = end
            idx += 1
    return clips_info


def ingest_video(
    index,
    embedder: Embedder,
    path: str,
    video_id: str | None = None,
    extra_metadata: dict | None = None,
) -> int:
    vid_base = video_id or os.path.splitext(os.path.basename(path))[0]

    # Check if video fits in a single clip
    try:
        from moviepy import VideoFileClip
        with VideoFileClip(path) as v:
            duration = v.duration
    except ImportError:
        duration = 0

    if duration <= MAX_CLIP_SECONDS:
        clips_info = [(path, 0.0, duration)]
        cleanup = []
    else:
        clips_info = _split_video(path, MAX_CLIP_SECONDS)
        cleanup = [c[0] for c in clips_info]

    vectors = []
    try:
        for i, (clip_path, start, end) in enumerate(clips_info):
            embedding = embedder.embed_video_clip(clip_path)
            vid = f"{vid_base}_clip_{i}"
            metadata = {
                "source": path,
                "modality": "video",
                "clip_index": i,
                "start_time": start,
                "end_time": end,
                "filename": os.path.basename(path),
            }
            if extra_metadata:
                metadata.update(extra_metadata)
            vectors.append((vid, embedding, metadata))
    finally:
        for tmp in cleanup:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    pc_ops.upsert(index, vectors, NAMESPACE)
    print(f"[video] Ingested {len(vectors)} clip(s) from '{os.path.basename(path)}'")
    return len(vectors)
