import faiss
import numpy as np

# Load your index
index = faiss.read_index("faiss_index/index.faiss")

# Get number of vectors and their dimension
ntotal = index.ntotal
dim = index.d

# Reconstruct all vectors
vectors = np.vstack([index.reconstruct(i) for i in range(ntotal)])

print("Total vectors:", vectors.shape)
print(vectors[:5])   # print first 5 vectors

#Export Vectors to CSV (Open in VS Code)
# import pandas as pd

# df = pd.DataFrame(vectors)
# df.to_csv("faiss_vectors.csv", index=False)

# print("Saved as faiss_vectors.csv")

# #Export with Metadata (LangChain)

# from langchain_community.vectorstores import FAISS


# from langchain_huggingface import HuggingFaceEmbeddings

# embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# db = FAISS.load_local(
#     "faiss_index",
#     embeddings=embeddings,
#     allow_dangerous_deserialization=True
# )

# # Extract documents & metadata
# docs = [d.page_content for d in db.docstore._dict.values()]
# metas = [d.metadata for d in db.docstore._dict.values()]

# # Save to CSV
# df = pd.DataFrame({
#     "vector": vectors.tolist(),
#     "text": docs,
#     "metadata": metas
# })

# df.to_csv("faiss_full_dump.csv", index=False)
# print("Saved faiss_full_dump.csv")


print("Vector count:", vectors.shape[0])
print("Embedding dimension:", vectors.shape[1])

#Visualize Embeddings in 2D
# import matplotlib
# matplotlib.use("Agg")  # Use non-GUI backend

# import matplotlib.pyplot as plt

# from sklearn.manifold import TSNE
# import matplotlib.pyplot as plt

# tsne = TSNE(
#     n_components=2,
#     learning_rate="auto",
#     perplexity= max(2, vectors.shape[0] // 2)   # adapt automatically
# )

# vec2d = tsne.fit_transform(vectors)

# plt.scatter(vec2d[:,0], vec2d[:,1])
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

documents = [
    "Apple is looking at buying a UK-based AI startup.",
    "Microsoft has released a new version of Windows.",
    "The weather today is sunny and warm.",
    "Football is the most popular sport in the world."
]
import matplotlib
matplotlib.use("Agg")  # headless backend

from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

tsne = TSNE(n_components=2, perplexity=2, learning_rate="auto")
vec2d = tsne.fit_transform(vectors)

plt.figure(figsize=(8,6))
plt.scatter(vec2d[:,0], vec2d[:,1])

for i, text in enumerate(documents):
    plt.annotate(f"Doc {i+1}", (vec2d[i,0], vec2d[i,1]))

plt.title("FAISS Vector Visualization")
plt.savefig("faiss_vectors.png")
print("Saved as faiss_vectors.png")


