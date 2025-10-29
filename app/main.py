## FastApi入口

import os, uuid, aiofiles
from fastapi import FastAPI, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app import SETTINGS
from app import extract_text
from app import split_into_chunks
from app import EMBEDDER
from app import CHROMA
from app import RERANKER
from app import dense_search, assemble_markdown
from app import call_llm
from app import UploadResp, SearchReq, AnswerReq
from fastapi import HTTPException
app = FastAPI(title="RAG with Chroma")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

os.makedirs("data", exist_ok=True)

# @app.post("/kb/docs/upload", response_model=UploadResp)
# async def upload(file: UploadFile):
#     try:
#         # 保存文件
#         doc_id = f"d_{uuid.uuid4().hex[:8]}"
#         path = f"data/{doc_id}_{file.filename}"
#         async with aiofiles.open(path, "wb") as f:
#             content = await file.read()
#             await f.write(content)
#
#         # 抽取 & 分块
#         text = extract_text(path)
#         chunks = split_into_chunks(text, SETTINGS.chunk_size, SETTINGS.chunk_overlap)
#
#         # 嵌入 & 入库
#         embs = EMBEDDER.encode(chunks)
#         metas = [{"doc_id": doc_id, "page": "", "section": "", "title": file.filename or ""} for _ in chunks]
#         CHROMA.add_with_embeddings(chunks, embs, metas)
#
#         return UploadResp(doc_id=doc_id, chunks=len(chunks))
#     except Exception as e:
#         import traceback;
#         traceback.print_exc()
#         raise HTTPException(status_code=500, detail=f"/kb/docs/upload failed: {e}")
#
# @app.post("/retrieval/search")
# async def search(req: SearchReq):
#     try:
#         hits = dense_search(req.query, top_k=req.top_k, where=req.filters)
#         if req.rerank_k:
#             hits = RERANKER.rank(req.query, hits, top_k=req.rerank_k)
#         return {"items": [{"content": d, "meta": m, "distance": dist} for (d, m, dist) in hits]}
#     except Exception as e:
#         import traceback;
#         traceback.print_exc()
#         raise HTTPException(status_code=500, detail=f"/retrieval/search failed: {e}")
#
# @app.post("/qa/answer")
# async def answer(req: AnswerReq):
#     try:
#         params = req.retrieval or {}
#         top_k = int(params.get("top_k", 12))
#         rerank_k = params.get("rerank_k", 6)
#
#         hits = dense_search(req.query, top_k=top_k, where=params.get("filters"))
#         if rerank_k:
#             hits = RERANKER.rank(req.query, hits, top_k=rerank_k)
#
#         md = assemble_markdown(hits, max_chars=1800)
#         out = call_llm(req.query, md, max_tokens=(req.llm or {}).get("max_tokens", 800))
#
#         cites = [{"doc_id": m.get("doc_id"), "title": m.get("title"), "page": m.get("page"), "section": m.get("section")}
#                  for (d, m, dist) in hits]
#
#         return {"answer": out, "citations": cites, "latency_ms": None, "debug": {"retrieval_topk": top_k, "rerank_topk": rerank_k}}
#     except Exception as e:
#         import traceback;
#         traceback.print_exc()
#         raise HTTPException(status_code=500, detail=f"/qa/answer failed: {e}")
# -*- coding: utf-8 -*-
"""
Streamlit front-end for the NEW FastAPI backend (app.main).
- Upload docs -> /kb/docs/upload
- Inspect retrieval -> /retrieval/search
- Ask & answer -> /qa/answer
"""

import os
import json
import time
import requests
import streamlit as st
from typing import Dict, Any, Optional, List

# -------- Config --------
DEFAULT_API_BASE = "http://127.0.0.1:8000"  # FastAPI 服务地址
API_BASE = os.getenv("RAG_API_BASE", DEFAULT_API_BASE)

# -------- Helpers --------
def api_post(path: str, json_data: Optional[Dict[str, Any]] = None,
             files: Optional[Dict[str, Any]] = None, timeout: int = 120):
    url = f"{API_BASE}{path}"
    try:
        resp = requests.post(url, json=json_data, files=files, timeout=timeout)
        if resp.headers.get("content-type", "").startswith("application/json"):
            data = resp.json()
        else:
            data = {"raw": resp.text}
        resp.raise_for_status()
        return True, data
    except requests.RequestException as e:
        # 尝试解析后端的 JSON 错误体
        err = None
        try:
            err = resp.json()
        except Exception:
            err = None
        return False, {"error": str(e), "detail": (err or {})}

def show_citations(citations: List[Dict[str, Any]]):
    if not citations:
        st.info("No citations.")
        return
    for i, c in enumerate(citations, 1):
        with st.expander(f"📎 Citation {i}", expanded=False):
            st.json({
                "doc_id": c.get("doc_id"),
                "title": c.get("title"),
                "page": c.get("page"),
                "section": c.get("section")
            })

# -------- Page Layout --------
st.set_page_config(page_title="RAG UI (FastAPI backend)", page_icon="🧠", layout="wide")
st.title("🧠 RAG (FastAPI backend) — Streamlit UI")

with st.sidebar:
    st.subheader("Backend")
    api_base_in = st.text_input("FastAPI Base URL", value=API_BASE, help="例如 http://127.0.0.1:8000")
    if api_base_in != API_BASE:
        API_BASE = api_base_in
        st.session_state["api_base"] = API_BASE

    st.markdown("---")
    st.subheader("Upload")
    up_chunk = st.number_input("Chunk size", min_value=200, max_value=2000, value=800, step=50)
    up_overlap = st.number_input("Chunk overlap", min_value=0, max_value=400, value=120, step=10)

    st.markdown("---")
    st.subheader("Retrieval / Answer")
    top_k = st.slider("Top-K recall", min_value=1, max_value=20, value=8)
    rerank_k = st.slider("Top-K rerank", min_value=0, max_value=20, value=6,
                         help="0 表示不重排")
    max_tokens = st.slider("Max answer tokens", min_value=128, max_value=4096, value=800, step=64)
    show_details = st.toggle("显示检索明细", value=True)

# 缓存已上传文档ID
if "uploaded_docs" not in st.session_state:
    st.session_state.uploaded_docs = []

# -------- Tabs --------
tab_upload, tab_search, tab_qa = st.tabs(["📤 上传文档", "🔎 检索测试", "💬 端到端问答"])

# ========== 上传 ==========
with tab_upload:
    st.subheader("上传并入库（/kb/docs/upload）")
    f = st.file_uploader("选择文件（txt / md / pdf / docx 等）", type=["txt","md","pdf","docx","doc"], accept_multiple_files=False)
    if f is not None:
        # 将 chunk 参数透传到后端（如果后端支持从 SETTINGS 读取，可忽略）
        st.caption(f"Chunk size: {up_chunk}, overlap: {up_overlap}")
        if st.button("开始上传"):
            with st.spinner("上传中…"):
                # Streamlit 的上传在内存文件对象，需要转为 ('file', (filename, file_bytes, mimetype))
                files = {"file": (f.name, f.getvalue(), f"type" if hasattr(f, "type") else "application/octet-stream")}
                ok, data = api_post("/kb/docs/upload", files=files)
            if ok:
                doc_id = data.get("doc_id")
                chunks = data.get("chunks")
                st.success(f"✅ 上传成功：doc_id = {doc_id}，chunks = {chunks}")
                if doc_id:
                    st.session_state.uploaded_docs.append(doc_id)
            else:
                st.error("上传失败")
                st.json(data)

    if st.session_state.uploaded_docs:
        st.info(f"已上传文档（本次会话）：{', '.join(st.session_state.uploaded_docs)}")

# ========== 检索 ==========
with tab_search:
    st.subheader("检索（/retrieval/search）")
    q = st.text_input("你的查询：", "这份文档的核心结论是什么？")
    # 允许选择 doc_id 过滤
    doc_filter = st.selectbox("按 doc_id 过滤（可选）", ["(不过滤)"] + st.session_state.uploaded_docs, index=0)
    req: Dict[str, Any] = {"query": q, "top_k": int(top_k)}
    if rerank_k > 0:
        req["rerank_k"] = int(rerank_k)
    if doc_filter != "(不过滤)":
        req["filters"] = {"doc_id": {"$eq": doc_filter}}

    if st.button("执行检索"):
        t0 = time.time()
        with st.spinner("检索中…"):
            ok, data = api_post("/retrieval/search", json_data=req)
        if ok:
            st.success(f"完成，耗时 {time.time() - t0:.2f}s")
            items = data.get("items", [])
            st.write(f"共返回 {len(items)} 条")
            if show_details:
                for i, it in enumerate(items, 1):
                    with st.expander(f"Hit #{i}", expanded=(i == 1)):
                        st.write("distance:", it.get("distance"))
                        st.json(it.get("meta"))
                        st.write(it.get("content"))
        else:
            st.error("检索失败")
            st.json(data)

# ========== 问答 ==========
with tab_qa:
    st.subheader("端到端问答（/qa/answer）")
    q2 = st.text_area("你的问题：", "请用三句话总结这份文档，并给出处段落引用。", height=100)

    doc_filter2 = st.selectbox("按 doc_id 过滤（可选）", ["(不过滤)"] + st.session_state.uploaded_docs, index=0, key="qa_filter")
    retrieval: Dict[str, Any] = {"top_k": int(top_k)}
    if rerank_k > 0:
        retrieval["rerank_k"] = int(rerank_k)
    if doc_filter2 != "(不过滤)":
        retrieval["filters"] = {"doc_id": {"$eq": doc_filter2}}

    req_qa = {
        "query": q2,
        "retrieval": retrieval,
        "llm": {"max_tokens": int(max_tokens)}
    }

    if st.button("开始回答"):
        t0 = time.time()
        with st.spinner("生成中…"):
            ok, data = api_post("/qa/answer", json_data=req_qa, timeout=300)
        if ok:
            st.success(f"完成，耗时 {time.time() - t0:.2f}s")
            st.markdown("### 🧾 回答")
            st.write(data.get("answer", ""))

            st.markdown("### 📎 引用")
            show_citations(data.get("citations", []))

            if show_details and data.get("debug"):
                st.markdown("### 🛠 Debug")
                st.json(data.get("debug"))
        else:
            st.error("回答失败")
            st.json(data)

st.caption(f"Backend: {API_BASE}")
