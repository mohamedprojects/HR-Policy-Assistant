# Modified from github.com/entbappy/Enterprise-IT-Support-Agentic-RAG-Copilot (Apache-2.0); see NOTICE.
from pathlib import Path
from typing import Iterable
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from docx import Document as DocxDocument

SUPPORTED = {".pdf", ".txt", ".docx", ".md"}

def load_file(path: Path) -> list[Document]:
    """Read one file and return it as a list of LangChain Documents."""
    docs = _read(path)
    for doc in docs:
        # Keep only the file name: same chunk IDs on every machine, no local paths in Pinecone
        doc.metadata["source"] = path.name
    return docs

def _read(path: Path) -> list[Document]:
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return PyPDFLoader(str(path)).load()
    elif suffix in {".txt", ".md"}:
        return TextLoader(str(path), encoding="utf-8").load()
    elif suffix == ".docx":
        doc = DocxDocument(str(path))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return [Document(page_content=text, metadata={"source": str(path)})]

    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")

def chunk_documents(documents: Iterable[Document]) -> list[Document]:
    """Split documents into chunks"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,        # max characters per chunk
        chunk_overlap=120,     # characters repeated between neighbouring chunks
        add_start_index=True,  # remember where each chunk starts in the original
    )
    return splitter.split_documents(list(documents))