"""Entry point for hosting the agent on WSO2 Agent Manager as a chat agent.

Exposes POST /chat on port 8000 -- the contract Agent Manager expects:
request {message, session_id, context}, response {response}. Unlike api/,
there's no auth or database here: the agent answers from one fixed
collection (CHROMA_COLLECTION, which is also the Pinecone namespace).

Run: `python main.py`
"""

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.agent.graph import build_graph
from app.config import settings

app = FastAPI(title="NoteMate Agent")

_agent = build_graph()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None
    context: dict = Field(default_factory=dict)


class ChatResponse(BaseModel):
    response: str


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    result = _agent.invoke(
        {
            "collection_name": settings.chroma_collection,
            "original_query": payload.message,
            "query": payload.message,
            "retry_count": 0,
            "generation_attempts": 0,
            "trace": [],
        }
    )
    return ChatResponse(response=result["answer"])


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
