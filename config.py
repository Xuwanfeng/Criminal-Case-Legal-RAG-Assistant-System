"""
Central configuration for the Criminal Case Legal RAG Assistant System.

The default paths are relative to this repository so that the project can be
uploaded to GitHub and reused on another machine without editing hard-coded
AutoDL paths.
"""

from pathlib import Path
import os
import torch

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "dataset"
TRAIN_FILE = Path(os.getenv("TRAIN_FILE", DATA_DIR / "train.json"))
VALIDATION_FILE = Path(os.getenv("VALIDATION_FILE", DATA_DIR / "validation.json"))
TEST_FILE = Path(os.getenv("TEST_FILE", DATA_DIR / "test.json"))

VECTOR_DB_PATH = Path(os.getenv("VECTOR_DB_PATH", BASE_DIR / "legal_vector_db"))
BM25_PATH = Path(os.getenv("BM25_PATH", BASE_DIR / "bm25_retriever.pkl"))
RETRIEVAL_CACHE = Path(os.getenv("RETRIEVAL_CACHE", BASE_DIR / "retrieval_cache.pkl"))

# You can use a local model path or a HuggingFace model name.
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
RERANKER_PATH = os.getenv("RERANKER_PATH", "BAAI/bge-reranker-base")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")

DEVICE = os.getenv("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

TOP_K_RETRIEVE = int(os.getenv("TOP_K_RETRIEVE", "10"))
TOP_K_RERANK = int(os.getenv("TOP_K_RERANK", "3"))

# Build-knowledge-base settings
MAX_CHUNK_CHARS = int(os.getenv("MAX_CHUNK_CHARS", "800"))
OVERLAP_CHARS = int(os.getenv("OVERLAP_CHARS", "80"))
