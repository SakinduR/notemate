import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    google_api_key: str = os.getenv("GOOGLE_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    embed_model_name: str = os.getenv("EMBED_MODEL_NAME", "BAAI/bge-small-en-v1.5")

    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    # "ollama" (local) or "groq" -- which backend the small helper LLM uses.
    small_llm_provider: str = os.getenv("SMALL_LLM_PROVIDER", "ollama").lower()
    groq_small_model: str = os.getenv("GROQ_SMALL_MODEL", "openai/gpt-oss-20b")

    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    reranker_model_name: str = os.getenv("RERANKER_MODEL_NAME", "BAAI/bge-reranker-base")

    chroma_host: str = os.getenv("CHROMA_HOST", "localhost")
    chroma_port: int = int(os.getenv("CHROMA_PORT", "8001"))
    chroma_collection: str = os.getenv("CHROMA_COLLECTION", "course_materials")

    # If CHROMA_API_KEY is set, app/vector_store.py talks to Chroma Cloud and
    # ignores CHROMA_HOST/PORT.
    chroma_api_key: str = os.getenv("CHROMA_API_KEY", "")
    chroma_tenant: str = os.getenv("CHROMA_TENANT", "")
    chroma_database: str = os.getenv("CHROMA_DATABASE", "")

    # If PINECONE_API_KEY is set it takes priority over both Chroma options.
    # Dimension must match EMBED_MODEL_NAME (bge-small-en-v1.5 -> 384).
    pinecone_api_key: str = os.getenv("PINECONE_API_KEY", "")
    pinecone_index: str = os.getenv("PINECONE_INDEX", "notemate")
    pinecone_dimension: int = int(os.getenv("PINECONE_DIMENSION", "384"))
    pinecone_cloud: str = os.getenv("PINECONE_CLOUD", "aws")
    pinecone_region: str = os.getenv("PINECONE_REGION", "us-east-1")

    data_dir: str = os.getenv("DATA_DIR", "./data")


settings = Settings()
