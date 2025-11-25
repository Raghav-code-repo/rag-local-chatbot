import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ============================================
# 1️⃣ Force offline mode (optional but safe)
# ============================================
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# ============================================
# 2️⃣ Load embedding model from local folder
# ============================================
local_model_path = r"D:/models/all-MiniLM-L6-v2"  #D:\models\all-MiniLM-L6-v2

embeddings = HuggingFaceEmbeddings(
    model_name=local_model_path
)

# ============================================
# 3️⃣ Sample documents to store in FAISS
# ============================================
documents = [
    "Apple is looking at buying a UK-based AI startup.",
    "Microsoft has released a new version of Windows.",
    "The weather today is sunny and warm.",
    "Football is the most popular sport in the world."
]

# ============================================
# 4️⃣ Create FAISS vector DB from documents
# ============================================
faiss_db = FAISS.from_texts(documents, embedding=embeddings)

# Save FAISS index to disk
faiss_db.save_local("faiss_index")

print("FAISS vector database created and saved successfully!")

# ============================================
# 5️⃣ Perform a similarity search
# ============================================
query = "Who released a new software update?"
results = faiss_db.similarity_search(query, k=2)

print("\n🔍 Search Results:")
for result in results:
    print(result.page_content)

