import os
import chromadb
from uuid import uuid4
from .settings import SETTINGS

class ChromaStore:
    def __init__(self):
        host = os.getenv("CHROMA_HOST", "").strip()
        if host:
            port = int(os.getenv("CHROMA_PORT", "8000"))
            self.client = chromadb.HttpClient(host=host, port=port)
        else:
            self.client = chromadb.PersistentClient(path=SETTINGS.chroma_dir)

        self.collection = self.client.get_or_create_collection(SETTINGS.chroma_collection)

    def add_with_embeddings(self, texts, embeddings, metadatas):
        ids = [uuid4().hex for _ in texts]
        self.collection.add(
            documents=texts, embeddings=embeddings, metadatas=metadatas, ids=ids
        )
        return ids

    def search(self, query_embedding, top_k=12, where=None):
        res = self.collection.query(
            query_embeddings=[query_embedding], n_results=top_k, where=where
        )
        docs  = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        return list(zip(docs, metas, dists))

CHROMA = ChromaStore()
