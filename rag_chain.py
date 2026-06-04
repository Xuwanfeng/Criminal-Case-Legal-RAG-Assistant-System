"""
Main RAG pipeline for criminal case legal analysis.

Pipeline:
    user question -> query rewrite -> hybrid retrieval -> reranking -> LLM answer
"""

import argparse
import json
import pickle
from typing import Any

import torch
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_core.prompts import PromptTemplate
from langchain_community.llms import Ollama
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from config import (
    VECTOR_DB_PATH,
    BM25_PATH,
    EMBED_MODEL,
    RERANKER_PATH,
    OLLAMA_MODEL,
    DEVICE,
    TOP_K_RETRIEVE,
    TOP_K_RERANK,
)


REWRITE_PROMPT = PromptTemplate(
    input_variables=["question"],
    template="""你是一名法律助手，擅长将口语化的法律咨询问题改写成规范的案件事实描述。

要求：
1. 用第三人称描述，例如“被告人”“被害人”。
2. 保留关键事实，包括行为、后果、场景、金额、伤情等。
3. 去掉情绪化表达，保留法律事实。
4. 如果问题本身已经是案件事实描述，原样返回即可。
5. 只输出改写后的案件事实，不要解释。

原始问题：{question}

案件事实描述：""",
)

QA_PROMPT = PromptTemplate(
    input_variables=["question", "cases", "candidate_accusations"],
    template="""你是一名中国刑事法律辅助分析助手。请根据用户案情和检索到的相似案例，分析可能涉及的罪名并给出建议。

用户案情：
{question}

由 Top-K 相似案例合并得到的候选罪名集合：
{candidate_accusations}

检索到的相似案例：
{cases}

请严格按以下结构回答：

1. 【主要可能罪名】
- 结合用户案情，列出最可能成立的罪名。
- 不要仅因为相似案例出现某罪名就直接认定，应结合行为方式、对象、结果和主观目的判断。

2. 【备选风险罪名】
- 列出需要进一步核实的可能罪名，并说明哪些事实成立时可能构成该罪名。

3. 【判断依据】
- 说明案情中哪些事实支持上述判断。
- 对容易混淆的罪名进行区分。

4. 【相似案例参考】
- 简要说明检索案例与用户案情的相似点和不同点。
- 不要捏造案例信息。

5. 【相关法条与量刑风险】
- 根据检索案例 metadata 中的法条和刑期信息进行概括。
- 信息不足时说明“需结合具体情节进一步判断”。

6. 【建议】
- 给出补充事实、证据保存、咨询律师等建议。

注意：
- 使用“可能涉嫌”“可能涉及”“需进一步核实”等表述。
- 不要直接断定用户已经构成犯罪。
- 本分析仅供学习和项目演示参考，不能替代律师意见。

分析：""",
)


def _invoke_text(chain: Any, payload: dict) -> str:
    """Convert LangChain output to plain text safely."""
    result = chain.invoke(payload)
    if isinstance(result, str):
        return result.strip()
    if hasattr(result, "content"):
        return str(result.content).strip()
    return str(result).strip()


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
    acc_set = normalize_acc_set(meta.get("accusation_all", ""))
    return acc_set or normalize_acc_set(meta.get("accusation", ""))


def format_accusations(acc_set: set[str]) -> str:
    return "、".join(sorted(acc_set)) if acc_set else "未知罪名"


def collect_candidate_accusations(docs: list[Any]) -> str:
    acc_set: set[str] = set()
    for doc in docs:
        acc_set |= get_doc_acc_set(doc)
    return format_accusations(acc_set)


def format_cases(docs: list[Any]) -> str:
    if not docs:
        return "未检索到相关案例。"

    parts: list[str] = []
    for i, doc in enumerate(docs, 1):
        meta = getattr(doc, "metadata", {}) or {}
        accusation = format_accusations(get_doc_acc_set(doc))
        articles = meta.get("articles", "[]")
        punishment = meta.get("punishment", "{}")
        content = getattr(doc, "page_content", "")[:300]

        try:
            p = json.loads(punishment) if isinstance(punishment, str) else punishment
            term = p.get("imprisonment", "")
            death = p.get("death_penalty", False)
            life = p.get("life_imprisonment", False)
            term_str = "死刑" if death else ("无期徒刑" if life else (f"有期徒刑{term}个月" if term else "未知"))
        except Exception:
            term_str = "未知"

        parts.append(
            f"案例{i}：\n"
            f"  罪名：{accusation}\n"
            f"  相关法条：刑法第{articles}条\n"
            f"  判决结果：{term_str}\n"
            f"  案情摘要：{content}...\n"
        )
    return "\n".join(parts)


def load_retrievers():
    if not VECTOR_DB_PATH.exists():
        raise FileNotFoundError(f"Vector database not found: {VECTOR_DB_PATH}. Run build_knowledge_base.py first.")
    if not BM25_PATH.exists():
        raise FileNotFoundError(f"BM25 index not found: {BM25_PATH}. Run build_knowledge_base.py first.")

    print(f"Loading embedding model: {EMBED_MODEL} on {DEVICE}")
    embeddings = HuggingFaceEmbeddings(
        model_name=str(EMBED_MODEL),
        model_kwargs={"device": DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )

    vector_db = Chroma(
        persist_directory=str(VECTOR_DB_PATH),
        embedding_function=embeddings,
    )
    vector_retriever = vector_db.as_retriever(search_kwargs={"k": TOP_K_RETRIEVE})

    with BM25_PATH.open("rb") as f:
        bm25_retriever = pickle.load(f)
    bm25_retriever.k = TOP_K_RETRIEVE

    return EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.6, 0.4],
    )


def load_reranker():
    print(f"Loading reranker: {RERANKER_PATH} on {DEVICE}")
    tokenizer = AutoTokenizer.from_pretrained(str(RERANKER_PATH))
    model = AutoModelForSequenceClassification.from_pretrained(str(RERANKER_PATH))
    model = model.to(DEVICE)
    model.eval()
    return tokenizer, model


def rerank(query: str, docs: list[Any], tokenizer: Any, model: Any, top_n: int = TOP_K_RERANK, batch_size: int = 64) -> list[Any]:
    if not docs:
        return []

    pairs = [[query, getattr(doc, "page_content", "")] for doc in docs]
    all_scores: list[float] = []

    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i + batch_size]
        with torch.no_grad():
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            scores = model(**inputs).logits.squeeze(-1)
            if scores.dim() == 0:
                all_scores.append(float(scores.cpu()))
            else:
                all_scores.extend(scores.cpu().tolist())

    ranked = sorted(zip(all_scores, docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in ranked[:top_n]]


class LegalRAGChain:
    def __init__(self):
        print("Initializing Legal RAG system...")
        self.retriever = load_retrievers()
        self.reranker_tokenizer, self.reranker_model = load_reranker()
        self.llm = Ollama(model=OLLAMA_MODEL, temperature=0.3)
        self.rewrite_chain = REWRITE_PROMPT | self.llm
        self.qa_chain = QA_PROMPT | self.llm
        print("Legal RAG system is ready.")

    def retrieve(self, query: str, top_k: int = TOP_K_RERANK) -> dict[str, Any]:
        """Run query rewrite, hybrid retrieval and reranking without answer generation."""
        rewritten_query = _invoke_text(self.rewrite_chain, {"question": query})
        docs = self.retriever.invoke(rewritten_query)
        top_docs = rerank(
            rewritten_query,
            docs,
            self.reranker_tokenizer,
            self.reranker_model,
            top_n=top_k,
        )
        return {
            "query": query,
            "rewritten_query": rewritten_query,
            "docs": top_docs,
        }

    def run(self, question: str, verbose: bool = True) -> dict[str, Any]:
        retrieve_result = self.retrieve(question, top_k=TOP_K_RERANK)
        rewritten = retrieve_result["rewritten_query"]
        top_docs = retrieve_result["docs"]

        if verbose:
            print(f"Original query: {question}")
            print(f"Rewritten query: {rewritten}")
            print(f"Reranked top docs: {len(top_docs)}")
            for i, doc in enumerate(top_docs, 1):
                print(f"Top{i}: {format_accusations(get_doc_acc_set(doc))} | {getattr(doc, 'page_content', '')[:80]}...")

        candidate_accusations = collect_candidate_accusations(top_docs)
        cases_text = format_cases(top_docs)

        answer = _invoke_text(self.qa_chain, {
            "question": question,
            "cases": cases_text,
            "candidate_accusations": candidate_accusations,
        })

        return {
            "question": question,
            "rewritten": rewritten,
            "candidate_accusations": candidate_accusations,
            "top_docs": top_docs,
            "answer": answer,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Criminal Case Legal RAG Assistant")
    parser.add_argument("--query", type=str, default=None, help="Single query. If empty, enter interactive mode.")
    parser.add_argument("--quiet", action="store_true", help="Only print final answer.")
    args = parser.parse_args()

    chain = LegalRAGChain()

    if args.query:
        result = chain.run(args.query, verbose=not args.quiet)
        print("\n" + "=" * 60)
        print(result["answer"])
        print("=" * 60)
        return

    print("Interactive mode. Type 'quit' to exit.")
    while True:
        try:
            question = input("请输入法律问题：").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExit.")
            break
        if question.lower() in {"quit", "exit", "q", "退出"}:
            break
        if not question:
            continue
        result = chain.run(question, verbose=True)
        print("\n" + "=" * 60)
        print(result["answer"])
        print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
