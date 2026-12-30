from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from rag_utils import retrieve, rag

EMBED_MODEL = "HarishMaths/Hotel-Policy-Embedding"
rag_api = Flask("AuroraStay Policy Assistant")
embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL, model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

def read_payload():
    data = request.get_json(silent=True) or {}
    query = data.get("query", "")
    if not isinstance(query, str) or not query.strip():
        return None, (jsonify({"error": "Provide a non-empty query."}), 400)
    try:
        k = max(1, min(int(data.get("k", 3)), 10))
    except (TypeError, ValueError):
        return None, (jsonify({"error": "k must be an integer from 1 to 10."}), 400)
    return (data, query.strip(), k), None

@rag_api.get("/")
def home():
    return jsonify({"service": "AuroraStay Policy Assistant", "status": "ready"})

@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    parsed, error = read_payload()
    if error: return error
    data, query, k = parsed
    return jsonify({"query": query, "k": k, "relevant_chunks": retrieve(query, k, vectorstore)})

@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    parsed, error = read_payload()
    if error: return error
    data, query, k = parsed
    answer, chunks = rag(query, k, data.get("model_name", "gpt-4o-mini"),
                         float(data.get("temperature", 0.0)), float(data.get("top_p", 1.0)),
                         int(data.get("max_tokens", 512)), vectorstore)
    return jsonify({"query": query, "k": k, "answer": answer, "relevant_chunks": chunks})

@rag_api.post("/v1/answer")
def answer_only():
    parsed, error = read_payload()
    if error: return error
    data, query, k = parsed
    answer, _ = rag(query, k, data.get("model_name", "gpt-4o-mini"),
                    float(data.get("temperature", 0.0)), float(data.get("top_p", 1.0)),
                    int(data.get("max_tokens", 512)), vectorstore)
    return jsonify({"answer": answer})

if __name__ == "__main__":
    rag_api.run(host="0.0.0.0", port=7860, debug=False)
