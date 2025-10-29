## 检索与拼接
from .svc_chroma import CHROMA
from .svc_embed import EMBEDDER

def dense_search(query, top_k=12, where=None):
    q_emb = EMBEDDER.encode([query])[0]
    hits = CHROMA.search(q_emb, top_k=top_k, where=where)
    return hits  # [(doc, meta, dist), ...]

def assemble_markdown(hits, max_chars=1800):
    md, used = [], 0
    for doc, meta, dist in hits:
        frag = f"- [doc_id={meta.get('doc_id','?')} page={meta.get('page','?')} section={meta.get('section','?')}]\\n{doc.strip()}"
        if used + len(frag) <= max_chars:
            md.append(frag); used += len(frag)
        else:
            break
    return "\n\n".join(md)
