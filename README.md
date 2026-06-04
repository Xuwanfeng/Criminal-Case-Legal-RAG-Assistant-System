# Criminal Case Legal RAG Assistant System

> A retrieval-augmented generation (RAG) system for Chinese criminal case analysis. The system builds a legal case knowledge base from structured criminal case data, retrieves similar cases using hybrid retrieval, reranks candidate cases with a cross-encoder reranker, and generates a reference legal analysis with a local LLM.

## 1. Project Overview

This project is designed for criminal case retrieval and legal-assistance scenarios. Given a user's case description or legal question, the system first rewrites the input into a more standardized case-fact style, retrieves similar criminal cases from a local knowledge base, reranks the retrieved candidates, and finally generates a structured reference answer based on the retrieved cases.

The project focuses on the following capabilities:

- Building a criminal case knowledge base from JSONL case data.
- Preserving legal metadata such as accusation, relevant articles, and imprisonment term.
- Combining BM25 sparse retrieval and embedding-based vector retrieval.
- Using a reranker model to improve the ranking quality of candidate cases.
- Generating legal reference answers through a local LLM served by Ollama.
- Providing both FastAPI backend service and Gradio web interface.
- Supporting offline retrieval/reranking evaluation with Recall@K, Hit@K, MRR, and Label-Recall@K.

> Disclaimer: This project is for learning, research, and demonstration only. It does not provide legal advice and cannot replace professional legal consultation.

---

## 2. System Architecture

The overall pipeline is shown below:

```text
User Input
   │
   ▼
Query Rewrite
   │  Convert informal legal questions into case-fact-style descriptions.
   │
   ▼
Hybrid Retrieval
   │  BM25 sparse retrieval + embedding-based vector retrieval.
   │
   ▼
Reranking
   │  Cross-encoder reranker scores query-case pairs and selects Top-K cases.
   │
   ▼
Prompt Construction
   │  Retrieved cases and metadata are formatted as evidence context.
   │
   ▼
LLM Generation
   │  Local Ollama model generates structured legal reference analysis.
   │
   ▼
Answer + Similar Cases
```

The core idea is to avoid relying only on an LLM's internal knowledge. Instead, the system grounds the generated answer in retrieved similar cases and their metadata.

---

## 3. Repository Structure

```text
criminal-case-legal-rag-assistant/
├── README.md                    # Project introduction and usage guide
├── requirements.txt             # Python dependencies
├── .gitignore                   # Files ignored by Git
├── config.py                    # Central configuration for paths, models and runtime settings
├── legal_tokenizer.py           # Jieba tokenizer used by BM25
├── build_knowledge_base.py      # Build Chroma vector database and BM25 index
├── rag_chain.py                 # Main RAG pipeline: rewrite, retrieval, rerank and generation
├── api_server.py                # FastAPI backend service
├── legal_ui.py                  # Gradio web demo
├── validate.py                  # Offline evaluation script
├── finetune_reranker.py         # Optional reranker fine-tuning script
└── dataset/
    ├── train.json               # Training data for knowledge-base construction
    ├── validation.json          # Validation data for optional reranker fine-tuning
    └── test.json                # Test data for offline evaluation
```

---

## 4. File-Level Explanation

### `config.py`

Centralizes all key paths and runtime settings. It avoids hard-coded machine-specific paths and makes the project easier to run on different environments.

Main configurations include:

- Dataset paths: `TRAIN_FILE`, `VALIDATION_FILE`, `TEST_FILE`
- Index paths: `VECTOR_DB_PATH`, `BM25_PATH`, `RETRIEVAL_CACHE`
- Model settings: `EMBED_MODEL`, `RERANKER_PATH`, `OLLAMA_MODEL`
- Runtime settings: `DEVICE`, `TOP_K_RETRIEVE`, `TOP_K_RERANK`
- Chunking settings: `MAX_CHUNK_CHARS`, `OVERLAP_CHARS`

Environment variables can be used to override the default settings. For example:

```bash
export EMBED_MODEL=/path/to/bge-small-zh-v1.5
export RERANKER_PATH=/path/to/bge-reranker-legal-finetuned
export OLLAMA_MODEL=qwen2.5:7b
```

---

### `legal_tokenizer.py`

Defines the Jieba tokenizer used by the BM25 retriever:

```python
def jieba_tokenizer(text: str) -> list[str]:
    return list(jieba.cut(text or ""))
```

This file is kept as a separate module because BM25 objects are saved with `pickle`, and the tokenizer function must be importable when the BM25 index is loaded again.

---

### `build_knowledge_base.py`

Builds the local legal case knowledge base.

Main steps:

1. Read criminal case data from `dataset/train.json`.
2. Extract the case fact and metadata fields.
3. Add a legal metadata header to each case chunk, including accusation and relevant articles.
4. Split long case facts by sentence boundary while preserving the metadata header.
5. Build the Chroma vector database with BGE embeddings.
6. Build the Jieba-BM25 retriever and save it as `bm25_retriever.pkl`.

Outputs:

```text
legal_vector_db/       # Chroma vector database
bm25_retriever.pkl     # BM25 retriever
```

Run:

```bash
python build_knowledge_base.py
```

---

### `rag_chain.py`

Implements the main RAG pipeline.

Main components:

1. **Query Rewrite**
   - Rewrites informal user questions into standardized case-fact descriptions.
   - Example: “我被人打伤了怎么办” → “被害人被他人殴打并造成伤情……”

2. **Hybrid Retrieval**
   - Loads Chroma vector retriever.
   - Loads BM25 retriever.
   - Combines both retrievers through weighted ensemble retrieval.

3. **Reranking**
   - Uses a cross-encoder reranker to score query-case pairs.
   - Selects the most relevant Top-K cases.

4. **Candidate Accusation Collection**
   - Extracts candidate accusations from retrieved case metadata.
   - Helps the LLM make a more grounded legal classification.

5. **LLM Answer Generation**
   - Formats retrieved cases as context.
   - Sends the context to a local Ollama model.
   - Generates a structured reference answer.

Run in command line mode:

```bash
python rag_chain.py --query "被告人盗窃他人手机，价值3000元，可能涉及什么罪名？"
```

Run in interactive mode:

```bash
python rag_chain.py
```

---

### `api_server.py`

Provides a FastAPI backend for the RAG system.

Main endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Service information |
| GET | `/health` | Health check |
| POST | `/chat` | Run the complete RAG QA pipeline |
| POST | `/retrieve` | Return rewritten query and reranked cases only |
| POST | `/feedback` | Save user feedback to local JSONL file |

Start the backend:

```bash
uvicorn api_server:app --host 0.0.0.0 --port 8000
```

Open API documentation:

```text
http://localhost:8000/docs
```

Example request:

```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"question":"被告人盗窃他人手机，价值3000元，可能涉及什么罪名？","verbose":false}'
```

---

### `legal_ui.py`

Provides a Gradio web interface.

The UI allows users to:

- Enter a criminal case description or legal question.
- View the generated legal reference answer.
- View retrieved similar cases.
- View debug information such as rewritten query and candidate accusations.

Run:

```bash
python legal_ui.py
```

Run with public sharing link:

```bash
python legal_ui.py --share
```

Default local address:

```text
http://localhost:7860
```

---

### `validate.py`

Runs offline evaluation for retrieval and reranking.

Main metrics:

- `Hybrid Recall@K`: whether the correct accusation appears in the hybrid retrieval results.
- `Rerank Hit@1`: whether the top-ranked reranked case hits the correct accusation.
- `Rerank Hit@K`: whether any Top-K reranked case hits the correct accusation.
- `MRR@K`: mean reciprocal rank of the first hit.
- `Label-Recall@K`: coverage of true accusation labels in Top-K results.

Run:

```bash
python validate.py
```

The script uses `dataset/test.json` and the previously built knowledge base.

---

### `finetune_reranker.py`

Optional script for fine-tuning a reranker on legal case pairs.

Main idea:

- Positive pairs: cases with the same accusation.
- Hard negative pairs: cases retrieved by vector search but with different accusations.
- Confusion negatives: manually strengthened negative pairs for easily confused accusations, such as theft vs robbery, intentional injury vs affray, fraud vs contract fraud.

Run this script only if a GPU environment and sufficient training data are available:

```bash
python finetune_reranker.py
```

After fine-tuning, set the reranker path in `config.py` or with an environment variable:

```bash
export RERANKER_PATH=/path/to/bge-reranker-legal-finetuned
```

---

## 5. Data Format

The dataset should be stored in JSONL format, where each line is one case record.

Example:

```json
{
  "fact": "被告人张某以非法占有为目的，秘密窃取他人手机一部，经鉴定价值人民币3000元。",
  "meta": {
    "accusation": ["盗窃"],
    "relevant_articles": [264],
    "term_of_imprisonment": {
      "death_penalty": false,
      "life_imprisonment": false,
      "imprisonment": 6
    }
  }
}
```

Recommended files:

```text
dataset/train.json        # Used to build the knowledge base
dataset/validation.json   # Used for reranker fine-tuning validation
dataset/test.json         # Used for offline evaluation
```

Due to dataset licensing restrictions, this repository does not include the original CAIL dataset. Users need to prepare the dataset by themselves.

---

## 6. Installation

### 6.1 Create Environment

```bash
conda create -n legal-rag python=3.10 -y
conda activate legal-rag
```

### 6.2 Install Dependencies

```bash
pip install -r requirements.txt
```

### 6.3 Prepare Local LLM with Ollama

Install Ollama and pull a local model, for example:

```bash
ollama pull qwen2.5:7b
```

Make sure the Ollama service is running before starting the RAG system.

---

## 7. Quick Start

### Step 1: Prepare Data

Place the dataset files under `dataset/`:

```text
dataset/train.json
dataset/validation.json
dataset/test.json
```

### Step 2: Build Knowledge Base

```bash
python build_knowledge_base.py
```

This creates:

```text
legal_vector_db/
bm25_retriever.pkl
```

### Step 3: Run RAG in Command Line

```bash
python rag_chain.py --query "被告人盗窃他人手机，价值3000元，可能涉及什么罪名？"
```

### Step 4: Start API Service

```bash
uvicorn api_server:app --host 0.0.0.0 --port 8000
```

Open:

```text
http://localhost:8000/docs
```

### Step 5: Start Web Demo

```bash
python legal_ui.py
```

Open:

```text
http://localhost:7860
```

---

## 8. Configuration

Default settings are defined in `config.py`. Most settings can be overridden with environment variables.

Examples:

```bash
export DEVICE=cuda
export TOP_K_RETRIEVE=10
export TOP_K_RERANK=3
export EMBED_MODEL=BAAI/bge-small-zh-v1.5
export RERANKER_PATH=BAAI/bge-reranker-base
export OLLAMA_MODEL=qwen2.5:7b
```

For local model paths:

```bash
export EMBED_MODEL=/home/user/models/bge-small-zh-v1.5
export RERANKER_PATH=/home/user/models/bge-reranker-legal-finetuned
```

---

## 9. Evaluation

After building the knowledge base, run:

```bash
python validate.py
```

The evaluation script measures both retrieval-stage and reranking-stage performance. This helps determine whether the performance bottleneck comes from initial retrieval or reranking.

Typical evaluation indicators include:

```text
Hybrid Recall@K
Rerank Hit@1
Rerank Hit@K
MRR@K
Label-Recall@K
```

---

## 10. Notes and Limitations

- The system depends on the quality and coverage of the case dataset.
- The generated answer is grounded in retrieved cases, but it may still contain errors.
- The system is not a substitute for professional legal advice.
- The default reranker can be replaced with a fine-tuned legal-domain reranker.
- Large files such as datasets, Chroma indexes, model weights, and cache files are ignored by Git and should be prepared locally.

---

## 11. Suggested GitHub Usage

Recommended repository name:

```text
criminal-case-legal-rag-assistant
```

Recommended project title:

```text
Criminal Case Legal RAG Assistant System
```

Recommended description:

```text
A Chinese criminal case legal assistant based on hybrid retrieval, reranking, and retrieval-augmented generation.
```
