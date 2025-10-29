## 请求/响应模型
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

class UploadResp(BaseModel):
    doc_id: str
    chunks: int
    status: str = "ok"

class SearchReq(BaseModel):
    query: str
    top_k: int = 12
    filters: Optional[Dict[str, Any]] = None
    rerank_k: Optional[int] = None

class AnswerReq(BaseModel):
    query: str
    retrieval: Optional[Dict[str, Any]] = None
    llm: Optional[Dict[str, Any]] = None
    format: str = "markdown"
