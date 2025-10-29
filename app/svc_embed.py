## BGE Embedding
from sentence_transformers import SentenceTransformer
import numpy as np
from .settings import SETTINGS

class Embedder:
    def __init__(self):
        self.model = SentenceTransformer(SETTINGS.embedding_model)
    def encode(self, texts):
        embs = self.model.encode(
            texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True
        )
        return np.array(embs, dtype="float32")

EMBEDDER = Embedder()
