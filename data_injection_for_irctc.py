"""
IRCTC RAG – Data injection pipeline.
Ingests PDFs from the script folder into Chroma Cloud (database from .env)
using Gemini embeddings. Uses .env for CHROMA_API_KEY, CHROMA_TENANT,
CHROMA_DATABASE, and GOOGLE_API_KEY.
"""

import os
import re
import uuid
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

# Chroma Cloud: CHROMA_API_KEY, CHROMA_TENANT, CHROMA_DATABASE in .env
# Collection for IRCTC docs (override with IRCTC_COLLECTION_NAME in .env)
IRCTC_COLLECTION_NAME = os.getenv("IRCTC_COLLECTION_NAME", "irctc_docs")

# Chunking for RAG
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200

# Gemini embedding model
GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-001"


def get_script_dir() -> Path:
    return Path(__file__).resolve().parent


def get_chroma_client():
    """Connect to Chroma Cloud from .env: CHROMA_API_KEY, CHROMA_TENANT, CHROMA_DATABASE."""
    api_key = os.getenv("CHROMA_API_KEY")
    if not api_key:
        raise ValueError("Set CHROMA_API_KEY in .env. See .env.example")
    tenant = os.getenv("CHROMA_TENANT")
    database = os.getenv("CHROMA_DATABASE")
    if tenant and database:
        return chromadb.CloudClient(tenant=tenant, database=database, api_key=api_key)
    return chromadb.CloudClient(api_key=api_key)


def get_gemini_embedding_function():
    """Gemini embedding function. Set GOOGLE_API_KEY in .env."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Set GOOGLE_API_KEY in .env for Gemini embeddings.")
    return embedding_functions.GoogleGenerativeAiEmbeddingFunction(
        api_key=api_key,
        model_name=GEMINI_EMBEDDING_MODEL,
        task_type="RETRIEVAL_DOCUMENT",
    )


def extract_text_from_pdf(pdf_path: Path) -> list[tuple[int, str]]:
    """Extract text per page. Returns list of (page_number, text)."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            pages.append((i + 1, text))
    return pages


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks."""
    if not text or len(text) <= chunk_size:
        return [text] if text else []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
    return chunks


def ingest_irctc_pdfs(
    folder: Path | None = None,
    collection_name: str = IRCTC_COLLECTION_NAME,
) -> tuple[int, list[str]]:
    """
    Ingest all PDFs from folder into Chroma Cloud (IRCTC database from .env).
    Uses Gemini embeddings. Returns (total chunks added, list of source filenames).
    """
    folder = folder or get_script_dir()

    pdf_files = sorted(folder.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {folder}")
        return 0, []

    client = get_chroma_client()
    gemini_ef = get_gemini_embedding_function()
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=gemini_ef,
    )

    all_ids: list[str] = []
    all_documents: list[str] = []
    all_metadatas: list[dict] = []
    sources_processed: list[str] = []

    for pdf_path in pdf_files:
        name = pdf_path.name
        print(f"Processing: {name}")
        try:
            pages = extract_text_from_pdf(pdf_path)
        except Exception as e:
            print(f"  Skip ({e})")
            continue

        sources_processed.append(name)
        for page_num, page_text in pages:
            for chunk_idx, chunk in enumerate(chunk_text(page_text)):
                doc_id = f"{name}_{page_num}_{chunk_idx}_{uuid.uuid4().hex[:8]}"
                all_ids.append(doc_id)
                all_documents.append(chunk)
                all_metadatas.append({"source": name, "page": page_num})

    if not all_documents:
        print("No text extracted from any PDF.")
        return 0, sources_processed

    batch_size = 100
    for i in range(0, len(all_ids), batch_size):
        ids_batch = all_ids[i : i + batch_size]
        docs_batch = all_documents[i : i + batch_size]
        metas_batch = all_metadatas[i : i + batch_size]
        collection.upsert(ids=ids_batch, documents=docs_batch, metadatas=metas_batch)

    db_name = os.getenv("CHROMA_DATABASE", "Chroma Cloud")
    print(
        f"Ingested {len(all_ids)} chunks from {len(sources_processed)} file(s) "
        f"into '{db_name}' / collection '{collection_name}' (Gemini embeddings)."
    )
    return len(all_ids), sources_processed


if __name__ == "__main__":
    count, sources = ingest_irctc_pdfs()
    print(f"Done. Chunks: {count}, Sources: {sources}")
