# app/__init__.py
from .settings import SETTINGS
from .utils_extractor import extract_text
from .utils_chunk import split_into_chunks
from .svc_embed import EMBEDDER
from .svc_chroma import CHROMA
from .svc_rerank import RERANKER
from .svc_retrieval import dense_search, assemble_markdown
from .svc_llm import call_llm
from .schemas import UploadResp, SearchReq, AnswerReq

__all__ = [
    "SETTINGS",
    "extract_text",
    "split_into_chunks",
    "EMBEDDER",
    "CHROMA",
    "RERANKER",
    "dense_search",
    "assemble_markdown",
    "call_llm",
    "UploadResp",
    "SearchReq",
    "AnswerReq",
]
