import faiss
import numpy as np
from .config import EMBEDDING_DIM

def build_faiss_index(embeddings: np.ndarray):
    embeddings = embeddings.astype("float32")
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(embeddings)
    return index
