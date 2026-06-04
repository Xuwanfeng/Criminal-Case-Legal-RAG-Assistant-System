"""
Build the legal case knowledge base.

Input:
    dataset/train.json

Each line should be a JSON object similar to CAIL format:
{
  "fact": "case fact text ...",
  "meta": {
    "accusation": ["盗窃"],
    "relevant_articles": [264],
    "term_of_imprisonment": {"death_penalty": false, "life_imprisonment": false, "imprisonment": 12}
  }
}

Output:
    legal_vector_db/       Chroma vector database
    bm25_retriever.pkl     BM25 retriever with Jieba tokenization
"""

import json
import pickle
import re
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever

from config import (
    TRAIN_FILE,
    VECTOR_DB_PATH,
    BM25_PATH,
    EMBED_MODEL,
    DEVICE,
    MAX_CHUNK_CHARS,
    OVERLAP_CHARS,
)
from legal_tokenizer import jieba_tokenizer


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    data: list[dict] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict) and item.get("fact"):
                data.append(item)
    return data


def split_with_header(header: str, fact: str, max_chars: int, overlap: int) -> list[str]:
    """Split long case facts by sentence boundary while preserving legal metadata header."""
    full = header + fact
    if len(full) <= max_chars:
        return [full]

    sentences = re.split(r"(?<=[。；！？\n])", fact)
    chunks: list[str] = []
    current = header

    for sent in sentences:
        if not sent:
            continue
        candidate = current + sent
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current != header:
                chunks.append(current)
                tail = current[-overlap:] if overlap > 0 else ""
            else:
                tail = ""
            current = header + tail + sent

    if current != header:
        chunks.append(current)

    return chunks or [header + fact[:max_chars]]


def build_documents(data: list[dict]) -> tuple[list[str], list[dict]]:
    texts: list[str] = []
    metadatas: list[dict] = []

    for item in data:
        fact = (item.get("fact") or "").strip()
        if not fact:
            continue

        meta = item.get("meta", {}) or {}
        accusations = meta.get("accusation", ["未知"])
        if isinstance(accusations, str):
            accusations = [accusations]
        if not accusations:
            accusations = ["未知"]

        acc_primary = str(accusations[0])
        acc_all = "|".join(str(x) for x in accusations)
        articles = meta.get("relevant_articles", [])
        punishment = meta.get("term_of_imprisonment", {})

        header = (
            f"【罪名】{acc_primary}\n"
            f"【相关法条】刑法第{articles}条\n"
            f"【案情】"
        )

        chunks = split_with_header(header, fact, MAX_CHUNK_CHARS, OVERLAP_CHARS)
        for chunk in chunks:
            texts.append(chunk)
            metadatas.append({
                "accusation": acc_primary,
                "accusation_all": acc_all,
                "articles": json.dumps(articles, ensure_ascii=False),
                "punishment": json.dumps(punishment, ensure_ascii=False),
            })

    return texts, metadatas


def main() -> None:
    print(f"Loading training data from: {TRAIN_FILE}")
    data = load_jsonl(TRAIN_FILE)
    print(f"Loaded {len(data)} valid cases.")

    texts, metadatas = build_documents(data)
    if not texts:
        raise RuntimeError("No valid documents were generated. Check your train.json format.")

    print(f"Generated {len(texts)} text chunks.")

    print(f"Loading embedding model: {EMBED_MODEL} on {DEVICE}")
    embeddings = HuggingFaceEmbeddings(
        model_name=str(EMBED_MODEL),
        model_kwargs={"device": DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )

    if VECTOR_DB_PATH.exists():
        print(f"Existing vector database found at {VECTOR_DB_PATH}. New data will be written to the same path.")

    print("Building Chroma vector database...")
    Chroma.from_texts(
        texts=texts,
        metadatas=metadatas,
        embedding=embeddings,
        persist_directory=str(VECTOR_DB_PATH),
    )
    print(f"Vector database saved to: {VECTOR_DB_PATH}")

    print("Building BM25 retriever with Jieba tokenizer...")
    bm25_retriever = BM25Retriever.from_texts(
        texts=texts,
        metadatas=metadatas,
        preprocess_func=jieba_tokenizer,
    )
    bm25_retriever.k = 10

    with BM25_PATH.open("wb") as f:
        pickle.dump(bm25_retriever, f)

    print(f"BM25 retriever saved to: {BM25_PATH}")


if __name__ == "__main__":
    main()
