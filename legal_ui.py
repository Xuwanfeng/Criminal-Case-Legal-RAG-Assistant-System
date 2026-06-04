"""
Gradio UI for the Criminal Case Legal RAG Assistant System.

Run:
    python legal_ui.py
    python legal_ui.py --share
"""

import argparse
import json

import gradio as gr

from rag_chain import LegalRAGChain


_rag_chain: LegalRAGChain | None = None


def get_rag_chain() -> LegalRAGChain:
    global _rag_chain
    if _rag_chain is None:
        _rag_chain = LegalRAGChain()
    return _rag_chain


def parse_punishment(punishment_str: str) -> str:
    try:
        p = json.loads(punishment_str) if isinstance(punishment_str, str) else punishment_str
        if p.get("death_penalty"):
            return "死刑"
        if p.get("life_imprisonment"):
            return "无期徒刑"
        term = p.get("imprisonment", 0)
        if term and term > 0:
            return f"有期徒刑 {term} 个月"
        return "缓刑/其他"
    except Exception:
        return "未知"


def run_rag_query(question: str):
    if not question or not question.strip():
        return "请输入案情或法律问题。", [], ""

    try:
        chain = get_rag_chain()
        result = chain.run(question, verbose=False)
        answer = result["answer"]

        cases = []
        for doc in result.get("top_docs", []):
            metadata = getattr(doc, "metadata", {}) or {}
            cases.append([
                metadata.get("accusation", "未知"),
                parse_punishment(metadata.get("punishment", "{}")),
                getattr(doc, "page_content", "")[:160] + "...",
            ])

        debug_info = (
            f"改写后查询：{result.get('rewritten', '')}\n\n"
            f"候选罪名集合：{result.get('candidate_accusations', '')}"
        )
        return answer, cases, debug_info
    except Exception as e:
        return f"系统错误：{e}\n\n请确认已经完成知识库构建，并启动 Ollama 模型。", [], ""


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Criminal Case Legal RAG Assistant") as demo:
        gr.Markdown(
            """
            # Criminal Case Legal RAG Assistant System

            输入刑事案情或法律问题，系统会进行 Query 改写、BM25 + 向量混合召回、Reranker 精排，并结合相似案例生成参考分析。

            ⚠️ 本系统仅用于学习和项目演示，不能替代专业律师意见。
            """
        )

        with gr.Row():
            with gr.Column(scale=2):
                question = gr.Textbox(
                    label="案情 / 法律问题",
                    lines=8,
                    placeholder="例如：我和别人发生冲突，对方先动手，我把对方打成轻伤，这种情况会怎么判断？",
                )
                submit = gr.Button("开始分析", variant="primary")
            with gr.Column(scale=3):
                answer = gr.Markdown(label="分析结果")

        cases = gr.Dataframe(
            headers=["罪名", "判决结果", "相似案例摘要"],
            label="Top-K 相似案例",
            row_count=3,
            wrap=True,
        )
        debug_info = gr.Textbox(label="检索调试信息", lines=4)

        submit.click(
            fn=run_rag_query,
            inputs=[question],
            outputs=[answer, cases, debug_info],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Gradio UI for Legal RAG")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link")
    parser.add_argument("--server-name", type=str, default="0.0.0.0")
    parser.add_argument("--server-port", type=int, default=7860)
    args = parser.parse_args()

    demo = build_demo()
    demo.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
