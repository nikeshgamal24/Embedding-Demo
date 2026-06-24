import os
from google import genai
from google.genai import types


class Embedder:
    def __init__(self):
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.model = "gemini-embedding-2"
        self.dimensions = int(os.environ.get("EMBEDDING_DIMENSIONS", "3072"))

    def _embed(self, contents) -> list[float]:
        result = self.client.models.embed_content(
            model=self.model,
            contents=contents,
            config=types.EmbedContentConfig(output_dimensionality=self.dimensions),
        )
        return result.embeddings[0].values

    def embed_text(self, text: str) -> list[float]:
        # Include retrieval task instruction in the prompt per Embedding 2 guidance
        prompt = f"Retrieve semantically similar content: {text}"
        return self._embed(prompt)

    def embed_image(self, path: str, description: str = "") -> list[float]:
        with open(path, "rb") as f:
            data = f.read()
        ext = path.lower().rsplit(".", 1)[-1]
        mime = "image/png" if ext == "png" else "image/jpeg"
        task_text = f"Retrieve content related to this image. {description}".strip()
        contents = types.Content(
            parts=[
                types.Part.from_text(text=task_text),
                types.Part.from_bytes(data=data, mime_type=mime),
            ]
        )
        return self._embed(contents)

    def embed_video_clip(self, path: str) -> list[float]:
        with open(path, "rb") as f:
            data = f.read()
        ext = path.lower().rsplit(".", 1)[-1]
        mime = "video/mp4" if ext == "mp4" else "video/quicktime"
        contents = types.Content(
            parts=[
                types.Part.from_text(text="Retrieve content related to this video clip:"),
                types.Part.from_bytes(data=data, mime_type=mime),
            ]
        )
        return self._embed(contents)
