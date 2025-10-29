## BGE-Reranker
from FlagEmbedding import FlagReranker
from .settings import SETTINGS

class Reranker:
    def __init__(self):
        # 没有 GPU 或显存紧张可改 small/base
        self.model = FlagReranker(SETTINGS.reranker_model, use_fp16=True)

    def rank(self, query, candidates, top_k=6):
        # candidates: [(doc, meta, dist), ...]
        pairs = [[query, c[0]] for c in candidates]
        scores = self.model.compute_score(pairs, batch_size=32)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [c for (c, s) in ranked[:top_k]]

RERANKER = Reranker()
