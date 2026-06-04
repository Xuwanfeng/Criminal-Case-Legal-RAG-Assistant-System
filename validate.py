"""
Offline evaluation for the RAG retrieval and reranking pipeline.

Metrics:
    Hybrid Recall@K
    Rerank Hit@1 / Hit@K
    MRR@K
    Label-Recall@K
"""

import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from config import (
    TEST_FILE,
    VECTOR_DB_PATH,
    BM25_PATH,
    RETRIEVAL_CACHE,
    EMBED_MODEL,
    RERANKER_PATH,
    DEVICE,
    TOP_K_RETRIEVE,
    TOP_K_RERANK,
)


USE_CACHE = True
MAX_TEST_SAMPLES = 500


def normalize_acc_set(accusations: Any) -> set[str]:
    if accusations is None:
        return set()
    if isinstance(accusations, str):
        if "|" in accusations:
            return {x.strip() for x in accusations.split("|") if x.strip()}
        return {accusations.strip()} if accusations.strip() else set()
    if isinstance(accusations, (list, tuple, set)):
        return {str(x).strip() for x in accusations if str(x).strip()}
    return {str(accusations).strip()} if str(accusations).strip() else set()


def get_doc_acc_set(doc: Any) -> set[str]:
    meta = getattr(doc, "metadata", {}) or {}
    return normalize_acc_set(meta.get("accusation_all", "")) or normalize_acc_set(meta.get("accusation", ""))


def get_pred_acc_set(docs: list[Any]) -> set[str]:
    pred: set[str] = set()
    for doc in docs:
        pred |= get_doc_acc_set(doc)
    return pred


def is_hit(true_accusations: Any, docs: list[Any]) -> bool:
    return bool(normalize_acc_set(true_accusations) & get_pred_acc_set(docs))


def rank_of_first_hit(true_accusations: Any, docs: list[Any]) -> int | None:
    for idx, doc in enumerate(docs, start=1):
        if is_hit(true_accusations, [doc]):
            return idx
    return None


def safe_rate(hit_count: int, total: int) -> float:
    return hit_count / total * 100 if total else 0.0


def load_test_data(path: Path, limit: int = MAX_TEST_SAMPLES) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Test file not found: {path}")

    raw_data: list[dict] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            fact = item.get("fact", "")
            if len(fact) >= 30 and fact.count("××") <= 5 and "犯××罪和××罪" not in fact:
                raw_data.append(item)
    return raw_data


def load_retriever():
    embeddings = HuggingFaceEmbeddings(
        model_name=str(EMBED_MODEL),
        model_kwargs={"device": DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_db = Chroma(persist_directory=str(VECTOR_DB_PATH), embedding_function=embeddings)
    vector_retriever = vector_db.as_retriever(search_kwargs={"k": TOP_K_RETRIEVE})

    with BM25_PATH.open("rb") as f:
        bm25_retriever = pickle.load(f)
    bm25_retriever.k = TOP_K_RETRIEVE

    return EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.6, 0.4],
    )


def load_reranker():
    tokenizer = AutoTokenizer.from_pretrained(str(RERANKER_PATH))
    model = AutoModelForSequenceClassification.from_pretrained(str(RERANKER_PATH))
    model = model.to(DEVICE)
    model.eval()
    return tokenizer, model


def rerank_batch(queries: list[str], docs_list: list[list[Any]], tokenizer: Any, model: Any, top_n: int, batch_size: int = 64):
    all_pairs = []
    doc_counts = []
    for query, docs in zip(queries, docs_list):
        pairs = [[query, getattr(doc, "page_content", "")] for doc in docs]
        all_pairs.extend(pairs)
        doc_counts.append(len(pairs))

    all_scores = []
    for i in range(0, len(all_pairs), batch_size):
        batch = all_pairs[i:i + batch_size]
        with torch.no_grad():
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            scores = model(**inputs).logits.squeeze(-1)
            if scores.dim() == 0:
                all_scores.append(float(scores.cpu()))
            else:
                all_scores.extend(scores.cpu().tolist())

    results = []
    offset = 0
    for docs, count in zip(docs_list, doc_counts):
        group_scores = all_scores[offset:offset + count]
        ranked = sorted(zip(group_scores, docs), key=lambda x: x[0], reverse=True)
        results.append([doc for _, doc in ranked[:top_n]])
        offset += count
    return results


def main() -> None:
    print("Loading test data...")
    test_data = load_test_data(TEST_FILE)
    if not test_data:
        raise RuntimeError("No valid test samples found.")

    if USE_CACHE and RETRIEVAL_CACHE.exists():
        print(f"Loading retrieval cache: {RETRIEVAL_CACHE}")
        with RETRIEVAL_CACHE.open("rb") as f:
            cache = pickle.load(f)
        all_queries = cache["queries"]
        all_docs_list = cache["docs"]
        all_true_accusations = cache["accusations"]
    else:
        print("Running hybrid retrieval...")
        retriever = load_retriever()
        all_queries, all_docs_list, all_true_accusations = [], [], []

        for item in tqdm(test_data, desc="Retrieval"):
            query = item.get("fact", "")
            docs = retriever.invoke(query)
            all_queries.append(query)
            all_docs_list.append(docs)
            all_true_accusations.append(item.get("meta", {}).get("accusation", ["未知"]))

        with RETRIEVAL_CACHE.open("wb") as f:
            pickle.dump({
                "queries": all_queries,
                "docs": all_docs_list,
                "accusations": all_true_accusations,
            }, f)

    tokenizer, model = load_reranker()
    all_reranked = rerank_batch(all_queries, all_docs_list, tokenizer, model, top_n=TOP_K_RERANK)

    total = len(all_queries)
    hybrid_hit = 0
    rerank_hit1 = 0
    rerank_hitk = 0
    mrr_sum = 0.0
    label_recall_sum_k = 0.0
    acc_total = defaultdict(int)
    acc_hit = defaultdict(int)

    for true_acc, reranked_docs, docs in zip(all_true_accusations, all_reranked, all_docs_list):
        true_set = normalize_acc_set(true_acc)
        pred_set_k = get_pred_acc_set(reranked_docs[:TOP_K_RERANK])

        if is_hit(true_set, docs[:TOP_K_RETRIEVE]):
            hybrid_hit += 1
        if is_hit(true_set, reranked_docs[:1]):
            rerank_hit1 += 1
        if is_hit(true_set, reranked_docs[:TOP_K_RERANK]):
            rerank_hitk += 1

        rank = rank_of_first_hit(true_set, reranked_docs[:TOP_K_RERANK])
        if rank is not None:
            mrr_sum += 1.0 / rank

        label_recall_sum_k += len(true_set & pred_set_k) / max(len(true_set), 1)

        for acc in true_set:
            acc_total[acc] += 1
            if acc in pred_set_k:
                acc_hit[acc] += 1

    print("\nEvaluation Results")
    print("=" * 60)
    print(f"Samples: {total}")
    print(f"Hybrid Recall@{TOP_K_RETRIEVE}: {safe_rate(hybrid_hit, total):.2f}%")
    print(f"Rerank Hit@1: {safe_rate(rerank_hit1, total):.2f}%")
    print(f"Rerank Hit@{TOP_K_RERANK}: {safe_rate(rerank_hitk, total):.2f}%")
    print(f"MRR@{TOP_K_RERANK}: {mrr_sum / total:.4f}")
    print(f"Label-Recall@{TOP_K_RERANK}: {label_recall_sum_k / total:.4f}")

    print("\nPer-label accuracy for frequent labels:")
    for acc, count in sorted(acc_total.items(), key=lambda x: x[1], reverse=True)[:20]:
        print(f"{acc}: {safe_rate(acc_hit[acc], count):.2f}% ({acc_hit[acc]}/{count})")


if __name__ == "__main__":
    main()
