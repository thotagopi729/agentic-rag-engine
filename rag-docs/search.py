import uuid
from pathlib import Path
import streamlit as st
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from chunker import chunk_text

from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams


def get_document_chunks(source_name: str | None = None, limit: int = 8) -> list[tuple[float, str]]:
    client = get_client()
    if not client.collection_exists(COLLECTION):
        return []
    scroll_filter = (
        Filter(must=[FieldCondition(key="source", match=MatchValue(value=source_name))])
        if source_name
        else None
    )
    points, _ = client.scroll(
        collection_name=COLLECTION,
        scroll_filter=scroll_filter,
        limit=limit,
        with_payload=True,
    )
    return [(1.0, f"[{p.payload.get('source', 'doc')}] {p.payload.get('text', '')}") for p in points]


def reset_db() -> None:
    client = get_client()
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )
    if NOTES_PATH.exists():
        add_document(NOTES_PATH.read_text(encoding="utf-8"), "notes.txt", _client=client)

COLLECTION = "knowledge_base"
DB_PATH = str(Path(__file__).parent / "qdrant_db")
NOTES_PATH = Path(__file__).parent / "notes.txt"


@st.cache_resource
def get_embedder() -> TextEmbedding:
    return TextEmbedding("BAAI/bge-small-en-v1.5")


@st.cache_resource
def get_client() -> QdrantClient:
    client = QdrantClient(path=DB_PATH)
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )
        if NOTES_PATH.exists():
            add_document(NOTES_PATH.read_text(encoding="utf-8"), "notes.txt", _client=client)
    return client


def add_document(text: str, source_name: str, _client: QdrantClient | None = None) -> int:
    chunks = chunk_text(text)
    if not chunks:
        return 0

    client = _client or get_client()
    embedder = get_embedder()
    vectors = list(embedder.passage_embed(chunks))

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vec.tolist(),
            payload={"text": chunk, "source": source_name},
        )
        for chunk, vec in zip(chunks, vectors)
    ]
    client.upsert(collection_name=COLLECTION, points=points)
    return len(chunks)


def search(question: str, k: int = 3) -> list[tuple[float, str]]:
    client = get_client()
    embedder = get_embedder()
    query_vec = next(embedder.query_embed(question)).tolist()

    results = client.query_points(
        collection_name=COLLECTION,
        query=query_vec,
        limit=k,
    ).points

    return [
        (hit.score, f"[{hit.payload.get('source', 'doc')}] {hit.payload.get('text', '')}")
        for hit in results
    ]