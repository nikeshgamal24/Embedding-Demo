import os
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

load_dotenv()

from src.embedder import Embedder
from src import pinecone_client as pc_ops
from src import rag

app = Flask(__name__)

# Initialise once at startup — shared across all requests
embedder = Embedder()
index = pc_ops.init_index()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    query = (data.get("query") or "").strip()
    namespace = data.get("namespace", "all")  # "all" | "text" | "images" | "videos"
    top_k = int(data.get("top_k", 5))

    if not query:
        return jsonify({"error": "Query is empty"}), 400

    namespaces = ["text", "images", "videos"] if namespace == "all" else [namespace]

    try:
        matches = rag.retrieve(index, embedder, query, top_k=top_k, namespaces=namespaces)
        answer_text = rag.answer(index, embedder, query, top_k=top_k)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    sources = []
    for m in matches:
        meta = m["metadata"]
        modality = meta.get("modality", "unknown")
        source = {
            "id": m["id"],
            "score": round(m["score"], 4),
            "modality": modality,
        }
        if modality == "text":
            source["snippet"] = meta.get("snippet", "")[:200]
            source["label"] = meta.get("source", "")
        elif modality == "image":
            source["label"] = meta.get("filename", "")
            source["description"] = meta.get("description", "")
        elif modality == "video":
            source["label"] = meta.get("filename", "")
            source["start"] = meta.get("start_time", 0)
            source["end"] = meta.get("end_time", 0)
        sources.append(source)

    return jsonify({"answer": answer_text, "sources": sources, "query": query})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n  Chat app running at http://localhost:{port}\n")
    app.run(debug=False, port=port)
