## 分块+overlap
import re

def split_into_chunks(text: str, chunk_size=600, overlap=100):
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    buf, chunks = [], []
    for p in paras:
        if len("".join(buf)) + len(p) < chunk_size:
            buf.append(p)
        else:
            content = "\n".join(buf)
            if content:
                chunks.append(content[:chunk_size])
            tail = content[-overlap:] if overlap > 0 else ""
            buf = [tail, p] if tail else [p]
    if buf:
        content = "\n".join(buf)
        chunks.append(content[:chunk_size])
    return chunks
