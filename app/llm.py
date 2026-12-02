from langchain_core.language_models.chat_models import BaseChatModel
from langchain_groq import ChatGroq
from llama_index.llms.google_genai import GoogleGenAI

from app.config import settings


def get_llm() -> GoogleGenAI:
    if not settings.google_api_key:
        raise ValueError("Missing GOOGLE_API_KEY in .env file")
    return GoogleGenAI(model=settings.gemini_model, temperature=0)


def get_small_llm() -> BaseChatModel:
    """The cheap model behind query planning, rewriting, grading and the
    groundedness check. Local Ollama by default; set SMALL_LLM_PROVIDER=groq
    for hosted deploys where there's no Ollama server to talk to.
    """
    if settings.small_llm_provider == "groq":
        if not settings.groq_api_key:
            raise ValueError("SMALL_LLM_PROVIDER=groq needs GROQ_API_KEY")
        return ChatGroq(model=settings.groq_small_model, api_key=settings.groq_api_key, temperature=0)
    # Imported here so the Agent Manager image (groq only) needn't install it.
    from langchain_ollama import ChatOllama

    return ChatOllama(model=settings.ollama_model, base_url=settings.ollama_base_url, temperature=0)
