import jieba

def jieba_tokenizer(text: str) -> list[str]:
    """Chinese tokenizer used by BM25Retriever."""
    return list(jieba.cut(text or ""))
