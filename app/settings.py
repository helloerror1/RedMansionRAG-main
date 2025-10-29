from pydantic import BaseModel
from dotenv import load_dotenv
import os

load_dotenv()

class Settings(BaseModel):
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com")
    openai_model: str = os.getenv("OPENAI_MODEL", "deepseek-chat")

    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    reranker_model: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-large")

    chroma_dir: str = os.getenv("CHROMA_DIR", "./chroma")
    chroma_collection: str = os.getenv("CHROMA_COLLECTION", "kb_main")

    chunk_size: int = int(os.getenv("CHUNK_SIZE", 600))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", 100))

SETTINGS = Settings()
