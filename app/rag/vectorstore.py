# Modified from github.com/entbappy/Enterprise-IT-Support-Agentic-RAG-Copilot (Apache-2.0); see NOTICE.
import hashlib
import time
from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from app.core.config import get_settings

settings = get_settings()

_embeddings = None
_vectorstore = None

def get_embeddings():
    """Return the local embedding model (loaded once)."""
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings

def ensure_index():
    """Connect to Pinecone and create the index if it doesn't exist yet."""
    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is missing in .env")

    pc = Pinecone(api_key=settings.pinecone_api_key)
    name = settings.pinecone_index_name
    if not pc.has_index(name):
        print(f"Creating Pinecone index '{name}' (dim={settings.embedding_dim}) ...")
        pc.create_index(
            name=name,
            dimension=settings.embedding_dim,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(name).status["ready"]:
            time.sleep(1)
    else:
        existing_dim = pc.describe_index(name).dimension
        if existing_dim != settings.embedding_dim:
            raise RuntimeError(
                f"Index '{name}' has dimension {existing_dim}, but the embedding model "
                f"needs {settings.embedding_dim}. Delete the index in the Pinecone console "
                f"or use a new PINECONE_INDEX_NAME."
            )

    return pc.Index(name)

def get_vectorstore():
    """Return a PineconeVectorStore instance."""
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = PineconeVectorStore(
            index=ensure_index(),
            embedding=get_embeddings(),
            namespace=settings.pinecone_namespace,
        )
    return _vectorstore

def get_retriever():
    """Return a retriever for the vectorstore."""
    return get_vectorstore().as_retriever(
        search_kwargs={"k": settings.top_k}
    )

def make_chunk_id(chunk) -> str:
    """Create a stable, unique ID for a document chunk."""
    # "page" matters for PDFs: start_index restarts at 0 on every page
    meta = chunk.metadata
    key = f"{meta.get('source')}:{meta.get('page', 0)}:{meta.get('start_index')}"
    return hashlib.md5(key.encode("utf-8")).hexdigest()

def add_documents(chunks):
    """Add document chunks to the vectorstore."""
    ids = [make_chunk_id(chunk) for chunk in chunks]
    return get_vectorstore().add_documents(chunks, ids=ids)