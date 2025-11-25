import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Optional: Force offline mode
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

# Local model path
local_model_path = r"D:/models/all-MiniLM-L6-v2"

# Load offline embeddings
embeddings = HuggingFaceEmbeddings(
    model_name=local_model_path
)

# Load FAISS index (must allow pickle load)
faiss_db = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

query = "AI startup acquisition"
results = faiss_db.similarity_search(query, k=2)

for r in results:
    print(r.page_content)
