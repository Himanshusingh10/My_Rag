"""
RAG query: user query → embed with Gemini → compare with Chroma embeddings →
retrieve top-k chunks (default 5) → generate best response with Gemini.
Uses .env: CHROMA_*, GOOGLE_API_KEY. Default collection matches IRCTC ingestion (irctc_docs).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

# Must match ingestion (e.g. data_injection_for_irctc uses irctc_docs)
COLLECTION_ID = os.getenv("IRCTC_COLLECTION_NAME", os.getenv("CHROMA_COLLECTION_NAME", "irctc_docs"))
GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-001"
GEMINI_GENERATION_MODEL = "gemini-2.5-flash"


def get_chroma_client():
    """Connect to Chroma Cloud. Set CHROMA_API_KEY, CHROMA_TENANT, CHROMA_DATABASE in .env."""
    api_key = os.getenv("CHROMA_API_KEY")
    if not api_key:
        raise ValueError(
            "Set CHROMA_API_KEY in .env (and optionally CHROMA_TENANT, CHROMA_DATABASE). "
            "See .env.example"
        )
    tenant = os.getenv("CHROMA_TENANT")
    database = os.getenv("CHROMA_DATABASE")
    if tenant and database:
        return chromadb.CloudClient(tenant=tenant, database=database, api_key=api_key)
    return chromadb.CloudClient(api_key=api_key)


def get_gemini_embedding_function():
    """Gemini embedding function for Chroma. Set GOOGLE_API_KEY in .env."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Set GOOGLE_API_KEY in .env for Gemini embeddings. See .env.example")
    return embedding_functions.GoogleGenerativeAiEmbeddingFunction(
        api_key=api_key,
        model_name=GEMINI_EMBEDDING_MODEL,
        task_type="RETRIEVAL_QUERY",
    )


def query_rag(
    queries: list[str],
    top_k: int = 5,
    collection_name: str = COLLECTION_ID,
    output_format: str = "pretty",
) -> list[dict]:
    """
    Run RAG retrieval for each query. Returns a list of results, one per query.
    Each result has: query, chunks (list of {text, metadata, distance}).
    """
    client = get_chroma_client()
    gemini_ef = get_gemini_embedding_function()
    collection = client.get_collection(
        name=collection_name,
        embedding_function=gemini_ef,
    )

    all_results = []
    for q in queries:
        q = q.strip()
        if not q:
            continue
        result = collection.query(
            query_texts=[q],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        # result has documents, metadatas, distances as lists of lists (one per query)
        docs = result["documents"][0] if result["documents"] else []
        metas = result["metadatas"][0] if result["metadatas"] else []
        dists = result["distances"][0] if result.get("distances") else [None] * len(docs)
        chunks = []
        for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists)):
            chunks.append({
                "rank": i + 1,
                "text": doc,
                "metadata": meta or {},
                "distance": dist,
            })
        all_results.append({
            "query": q,
            "top_k": top_k,
            "chunks": chunks,
        })
    return all_results


def generate_answer(
    query: str,
    chunks: list[dict],
    model_name: str = GEMINI_GENERATION_MODEL,
) -> str:
    """
    LLM answer: build prompt from retrieved chunks + user query, call Gemini, return response.
    Uses only the provided chunks as context; cites source/page when useful.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return "(Set GOOGLE_API_KEY in .env to generate answers.)"
    genai.configure(api_key=api_key)
    context_parts = []
    for i, c in enumerate(chunks, 1):
        if not c.get("text"):
            continue
        meta = c.get("metadata") or {}
        source = meta.get("source", "document")
        page = meta.get("page", "")
        ref = f"[Chunk {i} | {source}" + (f", page {page}" if page else "") + "]"
        context_parts.append(f"{ref}\n{c['text']}")
    context = "\n\n---\n\n".join(context_parts) if context_parts else "(No retrieved context available.)"
    prompt = f"""You are a helpful RAG assistant. Answer the user's question using ONLY the following retrieved document chunks. Base your answer strictly on this context. If the chunks do not contain enough information, say so clearly. Keep the answer concise and user-friendly. You may refer to the source (e.g. document name or page) when it helps.

RETRIEVED CHUNKS (use these as the only source of truth):
{context}

USER QUERY: {query}

Your answer (based only on the chunks above):"""
    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(prompt)
        if response and response.text:
            return response.text.strip()
        return "(No response from model.)"
    except Exception as e:
        return f"(Error generating response: {e})"


def main():
    parser = argparse.ArgumentParser(
        description="RAG query: retrieve top-k chunks for one or more queries (with metadata)."
    )
    parser.add_argument(
        "queries",
        nargs="*",
        help="Query strings. If none given, read one query per line from stdin.",
    )
    parser.add_argument(
        "-k", "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve per query (default: 5).",
    )
    parser.add_argument(
        "--collection",
        default=COLLECTION_ID,
        help="Chroma collection name (default: from CHROMA_COLLECTION_NAME or fallback).",
    )
    parser.add_argument(
        "-f", "--format",
        choices=("pretty", "json"),
        default="pretty",
        help="Output format: pretty (human-readable) or json (default: pretty).",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip LLM answer generation; only return retrieved chunks and metadata.",
    )
    parser.add_argument(
        "--model",
        default=GEMINI_GENERATION_MODEL,
        help=f"Gemini model for answer generation (default: {GEMINI_GENERATION_MODEL}).",
    )
    args = parser.parse_args()

    queries = args.queries
    if not queries:
        # Read from stdin, one query per line
        if sys.stdin.isatty():
            print("Enter queries (one per line). Press Ctrl+Z then Enter (Windows) or Ctrl+D (Unix) when done.", file=sys.stderr)
        queries = [line.strip() for line in sys.stdin if line.strip()]

    if not queries:
        print("No queries provided. Pass queries as arguments or via stdin.", file=sys.stderr)
        sys.exit(1)

    try:
        results = query_rag(
            queries=queries,
            top_k=args.top_k,
            collection_name=args.collection,
            output_format=args.format,
        )
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    # Generate LLM answer for each result (context + query -> user-friendly response)
    if not args.no_llm:
        for res in results:
            res["answer"] = generate_answer(
                query=res["query"],
                chunks=res["chunks"],
                model_name=args.model,
            )
    else:
        for res in results:
            res["answer"] = None

    if args.format == "json":
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return

    # Pretty print: chunks first, then final response at end per query
    for res in results:
        print("=" * 60)
        print(f"Query: {res['query']}")
        print(f"Top-{res['top_k']} chunks:")
        print("-" * 60)
        for c in res["chunks"]:
            meta = c.get("metadata") or {}
            meta_str = ", ".join(f"{k}={v}" for k, v in meta.items())
            dist_str = f" (distance: {c['distance']:.4f})" if c.get("distance") is not None else ""
            print(f"  [{c['rank']}] {meta_str}{dist_str}")
            print(f"      {c['text'][:200]}{'...' if len(c['text']) > 200 else ''}")
            print()
        if res.get("answer") is not None:
            print("-" * 60)
            print("Response:")
            print(res["answer"])
        print()


if __name__ == "__main__":
    main()
