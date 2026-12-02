from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from llama_index.core.storage.storage_context import StorageContext
from llama_index.core.vector_stores.types import BasePydanticVectorStore
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from pinecone.exceptions import NotFoundException

from app.config import settings

if TYPE_CHECKING:
    import chromadb

# chromadb and the LlamaIndex Chroma integration are imported inside the
# Chroma-only code paths below, not at module load. The Agent Manager image
# (Dockerfile.agent) only ever talks to Pinecone and doesn't install them --
# see requirements.agent.txt.

# Backend selection, first match wins: PINECONE_API_KEY -> Pinecone,
# CHROMA_API_KEY -> Chroma Cloud, otherwise the local Chroma server.
# A "collection" (one per api/ Session) maps to a Pinecone *namespace* inside
# a single shared index -- Pinecone has no per-collection objects, and
# free-tier projects only get a handful of indexes.


def _use_pinecone() -> bool:
    return bool(settings.pinecone_api_key)


@lru_cache(maxsize=1)
def _pinecone_index():
    pc = Pinecone(api_key=settings.pinecone_api_key)
    if not pc.has_index(settings.pinecone_index):
        pc.create_index(
            name=settings.pinecone_index,
            dimension=settings.pinecone_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )
    return pc.Index(settings.pinecone_index)


def _chroma_client() -> chromadb.ClientAPI:
    import chromadb

    if settings.chroma_api_key:
        return chromadb.CloudClient(
            tenant=settings.chroma_tenant or None,
            database=settings.chroma_database or None,
            api_key=settings.chroma_api_key,
        )
    return chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)


def get_chroma_collection(collection_name: str | None = None):
    return _chroma_client().get_or_create_collection(collection_name or settings.chroma_collection)


def list_chunk_metadata(collection_name: str | None = None) -> list[dict]:
    """Metadata dict of every chunk in the collection -- used to work out
    which documents exist (see agent/nodes.py::_list_available_documents).
    """
    name = collection_name or settings.chroma_collection
    if _use_pinecone():
        # Pinecone can't "get all". A query with a constant non-zero vector
        # returns up to 1000 chunks (the cap when metadata is included),
        # which is enough to see every distinct file in a session.
        result = _pinecone_index().query(
            vector=[1.0] * settings.pinecone_dimension,
            top_k=1000,
            include_metadata=True,
            namespace=name,
        )
        return [dict(match.metadata or {}) for match in result.matches]
    return get_chroma_collection(name).get(include=["metadatas"])["metadatas"]


def delete_collection(collection_name: str) -> None:
    """Best-effort delete -- a session that never had a document ingested
    never had a Chroma collection created for it, so "already gone" isn't
    an error here.
    """
    if _use_pinecone():
        try:
            _pinecone_index().delete(delete_all=True, namespace=collection_name)
        except NotFoundException:
            pass
        return
    from chromadb.errors import NotFoundError

    try:
        _chroma_client().delete_collection(collection_name)
    except NotFoundError:
        pass


def get_vector_store(collection_name: str | None = None) -> BasePydanticVectorStore:
    name = collection_name or settings.chroma_collection
    if _use_pinecone():
        return PineconeVectorStore(pinecone_index=_pinecone_index(), namespace=name)
    from llama_index.vector_stores.chroma import ChromaVectorStore

    return ChromaVectorStore(chroma_collection=get_chroma_collection(name))


def get_storage_context(vector_store: BasePydanticVectorStore | None = None) -> StorageContext:
    return StorageContext.from_defaults(vector_store=vector_store or get_vector_store())
