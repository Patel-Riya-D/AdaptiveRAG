# AdaptiveRAG - RAG Combo Lab

A comprehensive Streamlit + FastAPI platform for comparing document extraction, chunking, embedding, and retrieval combinations before final generation. Test different pipeline configurations to optimize RAG performance.

## Features

- **Multi-format document support**: PDF, DOCX, Markdown, TXT
- **Flexible extraction methods**: Multiple extraction strategies with MarkItDown conversion
- **Configurable chunking**: Adjustable chunk sizes and overlap settings
- **Metadata enrichment**: Automatic metadata extraction from chunks
- **Embeddings & Vector search**: Azure OpenAI embeddings with FAISS vector store
- **Session management**: Track and compare extraction/chunking combinations
- **REST API**: FastAPI endpoints for pipeline execution and retrieval
- **Debug views**: Raw conversion outputs and processing pipeline visibility

## Problem Statement

- **Challenge**: Evaluating and tuning RAG pipelines requires iterating across many combinations of document conversion, extraction, chunking, embedding, and retrieval settings. This is time-consuming, non-reproducible, and hard to compare across document types, extraction strategies, and embedding configurations.

## Our Solution

- **AdaptiveRAG (RAG Combo Lab)**: An interactive platform and API for systematically experimenting with RAG pipeline combinations. It lets you:
    - Upload documents and convert them into structured text
    - Apply and compare multiple extraction and chunking methods
    - Enrich chunks with metadata and compute embeddings
    - Store embeddings in FAISS and run retrieval experiments
    - Track session history to reproduce and compare runs
    - Inspect raw conversion and debug views for validation

This enables reproducible experimentation, faster iteration, and clearer comparisons when designing production-ready RAG systems.

## Project Structure

```
AdaptiveRAG/
├── app.py                          # Streamlit entry point
├── requirements.txt                # Python dependencies
├── README.md
└── rag_combo_lab/
    ├── config.py                   # Configuration management
    ├── pipeline.py                 # Main RAG pipeline orchestration
    ├── schemas.py                  # Data models
    ├── text_utils.py               # Text processing utilities
    ├── api/                        # FastAPI application
    │   ├── main.py                 # API server setup
    │   ├── state.py                # API state management
    │   └── routes/
    │       ├── pipeline.py         # Pipeline route handlers
    │       └── retrieval.py        # Retrieval route handlers
    ├── chunking/                   # Document chunking
    │   └── chunkers.py
    ├── conversion/                 # Document format conversion
    │   └── converter.py
    ├── embeddings/                 # Embedding generation
    │   └── azure.py
    ├── extraction/                 # Document extraction
    │   └── extractors.py
    ├── frontend/                   # Streamlit UI
    │   └── streamlit_app.py
    ├── generation/                 # LLM generation
    │   └── azure_llm.py
    ├── metadata_extraction/        # Metadata enrichment
    │   └── extractor.py
    ├── retrieval/                  # Retrieval service
    │   └── service.py
    └── vector_store/               # Vector storage
        └── faiss_store.py
└── tests/                          # Test suite
    └── test_combinations.py
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd AdaptiveRAG
```

2. Create and activate virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create `.env` file with Azure configuration (see Configuration section below)

## Running the Application

### Streamlit Frontend

```bash
streamlit run app.py
```

The Streamlit app provides an interactive interface for:
- Uploading documents
- Selecting extraction/chunking methods
- Configuring pipeline parameters
- Viewing results and comparison history

### FastAPI Server (Optional)

```bash
uvicorn rag_combo_lab.api.main:app --reload
```

API endpoints:
- `GET /health` - Health check
- Pipeline and retrieval routes available at `/api/*`


```

## Testing

Run the test suite:
```bash
pytest tests/
```

## Tech Stack

- **Frontend**: Streamlit
- **Backend API**: FastAPI, Uvicorn
- **LLM & Embeddings**: Azure OpenAI
- **Vector Store**: FAISS
- **Document Processing**: MarkItDown, Unstructured, python-docx, pypdf
- **Text Splitting**: LangChain
- **Testing**: Pytest

## Development

The pipeline follows this flow:
1. **Conversion**: MarkItDown converts documents to structured text
2. **Extraction**: Apply extraction method to parse content
3. **Chunking**: Split extracted content using configured method
4. **Metadata**: Optionally enrich chunks with metadata
5. **Embeddings**: Generate embeddings for vector search
6. **Storage**: Store embeddings in FAISS vector store
7. **Retrieval**: Query vector store and retrieve relevant chunks
8. **Generation**: Use LLM to generate responses from retrieved context

