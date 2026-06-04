"""
Fine-tune a BGE reranker with positive, random negative and hard negative case pairs.

This script is optional. The RAG system can run with the default reranker first.
For better legal-domain ranking, build the knowledge base and then run this script.
"""

import json
import os
import pickle
import random
from collections import defaultdict
from pathlib import Path

from sentence_transformers import CrossEncoder, InputExample
from torch.utils.data import DataLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from config import TRAIN_FILE, VALIDATION_FILE, VECTOR_DB_PATH, EMBED_MODEL, DEVICE


SAVE_PATH = Path(os.getenv("SAVE_PATH", "models/bge-reranker-legal-finetuned"))
BASE_RERANKER_MODEL = os.getenv("BASE_RERANKER_MODEL", "BAAI/bge-reranker-base")
HARD_NEG_CACHE = Path(os.getenv("HARD_NEG_CACHE", "hard_neg_cache.pkl"))
VAL_HARD_NEG_CACHE = Path(os.getenv("VAL_HARD_NEG_CACHE", "val_hard_neg_cache.pkl"))

EPOCHS = int(os.getenv("EPOCHS", "3"))
WARMUP_STEPS = int(os.getenv("WARMUP_STEPS", "800"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))
TRAIN_QUERY_LIMIT = int(os.getenv("TRAIN_QUERY_LIMIT", "30000"))
VAL_QUERY_LIMIT = int(os.getenv("VAL_QUERY_LIMIT", "2000"))

MAX_PER_ACC = {
    "盗窃": 300,
    "故意伤害": 300,
    "诈骗": 300,
    "抢劫": 200,
    "聚众斗殴": 150,
    "故意杀人": 150,
    "寻衅滋事": 150,
    "合同诈骗": 150,
    "信用卡诈骗": 150,
    "职务侵占": 150,
    "抢夺": 150,
}
DEFAULT_MAX = 100

HARD_CONFUSION_PAIRS = {
    "盗窃": [("抢劫", 3), ("抢夺", 2), ("职务侵占", 2), ("信用卡诈骗", 2)],
    "故意伤害": [("聚众斗殴", 3), ("故意杀人", 3), ("寻衅滋事", 2), ("抢劫", 2), ("过失致人死亡", 2)],
    "诈骗": [("合同诈骗", 3), ("信用卡诈骗", 2), ("集资诈骗", 2), ("贪污", 2)],
}


def load_data(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    data = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                item = json.loads(line.strip())
            except json.JSONDecodeError:
                continue
            if item.get("fact") and len(item["fact"]) > 30 and item.get("meta", {}).get("accusation"):
                data.append(item)
    return data


def group_facts_by_accusation(data: list[dict]) -> dict[str, list[str]]:
    acc_to_facts = defaultdict(list)
    for item in data:
        acc = item["meta"]["accusation"][0]
        acc_to_facts[acc].append(item["fact"].strip())
    return acc_to_facts


def stratified_sample(data: list[dict], total_limit: int) -> list[dict]:
    acc_to_data = defaultdict(list)
    for item in data:
        acc_to_data[item["meta"]["accusation"][0]].append(item)

    sampled = []
    for acc, items in sorted(acc_to_data.items(), key=lambda x: len(x[1]), reverse=True):
        limit = MAX_PER_ACC.get(acc, min(int(len(items) * 0.8), DEFAULT_MAX))
        sampled.extend(random.sample(items, min(len(items), limit)))
        if len(sampled) >= total_limit:
            break

    random.shuffle(sampled)
    return sampled[:total_limit]


def load_vector_db():
    embeddings = HuggingFaceEmbeddings(
        model_name=str(EMBED_MODEL),
        model_kwargs={"device": DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )
    return Chroma(persist_directory=str(VECTOR_DB_PATH), embedding_function=embeddings)


def get_hard_negatives(vector_db, query: str, true_acc: str, top_k: int = 15) -> list[str]:
    results = vector_db.similarity_search(query, k=top_k)
    return [
        doc.page_content for doc in results
        if doc.metadata.get("accusation", "") != true_acc
        and doc.page_content.strip() != query
    ]


def build_cache(data: list[dict], cache_file: Path, vector_db) -> dict[str, list[str]]:
    if cache_file.exists():
        with cache_file.open("rb") as f:
            return pickle.load(f)

    cache = {}
    for i, item in enumerate(data):
        if i % 1000 == 0:
            print(f"Hard negative mining: {i}/{len(data)}")
        query = item["fact"].strip()
        true_acc = item["meta"]["accusation"][0]
        cache[query] = get_hard_negatives(vector_db, query, true_acc)

    with cache_file.open("wb") as f:
        pickle.dump(cache, f)
    return cache


def build_train_samples(data: list[dict], acc_to_facts: dict[str, list[str]], hard_neg_cache: dict[str, list[str]]) -> list[InputExample]:
    samples = []
    random.seed(42)

    for item in data:
        query = item["fact"].strip()
        true_acc = item["meta"]["accusation"][0]

        pos_pool = [f for f in acc_to_facts[true_acc] if f != query]
        if not pos_pool:
            continue
        samples.append(InputExample(texts=[query, random.choice(pos_pool)], label=1.0))

        hard_negs = hard_neg_cache.get(query, [])
        if hard_negs:
            samples.append(InputExample(texts=[query, random.choice(hard_negs)], label=0.0))

        if true_acc in HARD_CONFUSION_PAIRS:
            for confused_acc, weight in HARD_CONFUSION_PAIRS[true_acc]:
                if confused_acc in acc_to_facts and acc_to_facts[confused_acc]:
                    for _ in range(weight):
                        samples.append(InputExample(texts=[query, random.choice(acc_to_facts[confused_acc])], label=0.0))

        other_accs = [a for a in acc_to_facts if a != true_acc]
        if other_accs:
            neg_acc = random.choice(other_accs)
            samples.append(InputExample(texts=[query, random.choice(acc_to_facts[neg_acc])], label=0.0))

    random.shuffle(samples)
    return samples


def evaluate(model: CrossEncoder, samples: list[InputExample], limit: int = 1000) -> float:
    eval_samples = samples[:limit]
    if not eval_samples:
        return 0.0

    correct = 0
    for sample in eval_samples:
        score = model.predict([sample.texts])[0]
        pred = 1.0 if score >= 0.5 else 0.0
        if pred == sample.label:
            correct += 1
    return correct / len(eval_samples)


def main() -> None:
    print("Loading data...")
    train_data = stratified_sample(load_data(TRAIN_FILE), TRAIN_QUERY_LIMIT)
    val_data = stratified_sample(load_data(VALIDATION_FILE), VAL_QUERY_LIMIT)

    train_acc_to_facts = group_facts_by_accusation(train_data)
    val_acc_to_facts = group_facts_by_accusation(val_data)

    print("Loading vector database for hard-negative mining...")
    vector_db = load_vector_db()

    train_cache = build_cache(train_data, HARD_NEG_CACHE, vector_db)
    val_cache = build_cache(val_data, VAL_HARD_NEG_CACHE, vector_db)

    train_samples = build_train_samples(train_data, train_acc_to_facts, train_cache)
    val_samples = build_train_samples(val_data, val_acc_to_facts, val_cache)

    print(f"Training samples: {len(train_samples)}")
    print(f"Validation samples: {len(val_samples)}")

    model = CrossEncoder(BASE_RERANKER_MODEL, num_labels=1, device=DEVICE)
    train_loader = DataLoader(train_samples, shuffle=True, batch_size=BATCH_SIZE)

    model.fit(
        train_dataloader=train_loader,
        epochs=EPOCHS,
        warmup_steps=WARMUP_STEPS,
        output_path=str(SAVE_PATH),
        show_progress_bar=True,
    )

    acc = evaluate(model, val_samples)
    print(f"Validation pair classification accuracy: {acc:.4f}")
    print(f"Model saved to: {SAVE_PATH}")


if __name__ == "__main__":
    main()
