# Insurance Document Analyzer

An AI-powered RAG (Retrieval-Augmented Generation) system for analyzing insurance policy documents. It supports both a Streamlit web UI and a REST API, using Google Gemini as the LLM and ChromaDB as the vector store.

## Features

- **Single Policy Claim Analysis** — Two-layer NLP parsing: first extracts structured data (procedure, age, policy duration) from a natural language query, then analyzes the claim against policy documents.
- **Comparative Policy Analysis** — Compare multiple policies for a specific condition or treatment.
- **REST API** — A FastAPI endpoint for programmatic access, secured with a Bearer token.
- **Multi-format Document Support** — Ingests PDF, DOCX, EML, TXT, HTML, CSV, XLSX, and PPTX files.

## Project Structure

```
.
├── data/               # Source policy documents (PDF, DOCX, etc.)
├── ingest.py           # Ingestion script: loads documents and builds the ChromaDB vector store
├── app.py              # Streamlit web application
├── api.py              # FastAPI REST API
└── requirements.txt
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment variables

Create a `.env` file in the project root:

```
GOOGLE_API_KEY=<your_google_api_key>
```

### 3. Add policy documents

Place your PDF (or other supported) policy documents in the `data/` folder. Alternatively, the ingestion script will prompt you to enter download URLs if the folder is empty.

### 4. Ingest documents

```bash
python ingest.py
```

This clears any existing `chroma_db/`, loads documents from `data/`, generates embeddings using `BAAI/bge-base-en-v1.5`, and persists the vector store locally.

## Running the App

### Streamlit UI

```bash
streamlit run app.py
```

Navigate to `http://localhost:8501`. The UI has three tabs:
- **Single Policy Analysis (NLP)** — Enter a claim scenario in plain English.
- **Compare Policies** — Compare policies across a specific topic.
- **Ingestion Info** — Details about supported document types.

### REST API

```bash
uvicorn api.py:app --reload
```

#### Endpoint: `POST /hackrx/run`

**Headers:**
```
Authorization: Bearer 46ad823705149cfa83afd508d5202b93a55a2145ea55cca073cd4b03b0e182e8
```

**Request body:**
```json
{
  "documents": "https://example.com/policy.pdf",
  "questions": [
    "A 45-year-old needs knee replacement surgery after 15 months on the policy. Is it covered?",
    "What is the grace period for premium payment?"
  ]
}
```

**Response:**
```json
{
  "answers": [
    "Decision: Rejected. Payout (INR): 0. Justification: ...",
    "The grace period is 30 days as per clause ..."
  ]
}
```

The API automatically classifies each question as either a **Detailed Claim Scenario** (triggers two-layer parsing + structured decision) or a **General Information Question** (triggers a direct RAG lookup).

## How It Works

1. **Ingestion (`ingest.py`)** — Documents are chunked, embedded with a HuggingFace model, and stored in a local ChromaDB instance.
2. **Query Classification** — Each query is classified by Gemini as a claim scenario or a general question.
3. **Two-Layer Parsing (claim scenarios)**
   - Layer 1: Extracts `procedure`, `age`, and `policy_duration_months` from the natural language query.
   - Layer 2: Runs a RAG query with a strict prompt to produce a structured `ClaimDecision` (Approved / Rejected / Information, payout amount, justification, red flags).
4. **General Q&A** — Direct RAG retrieval with an anti-hallucination prompt; returns "not found" if the answer isn't in the documents.

## Models Used

| Component | Model |
|-----------|-------|
| LLM | `models/gemini-1.5-flash-latest` (Google Gemini) |
| Embeddings | `BAAI/bge-base-en-v1.5` (HuggingFace) |
| Vector Store | ChromaDB (local persistent) |
