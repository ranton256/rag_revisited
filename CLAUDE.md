# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Setup

### Python Environment
Always use a virtual environment. The project requires Python 3.10+.

```bash
python -mvenv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

### API Keys Required
Create `.env` file with:
```
OPENAI_API_KEY="<token>"
HUGGINGFACEHUB_API_TOKEN="<token>"
```

For Streamlit, also create `.streamlit/secrets.toml` with the same keys.

## Common Commands

### Testing
```bash
# Run all unit tests
pytest tests/unit/ -v

# Run tests with coverage
pytest tests/unit/ --cov=. --cov-report=html

# Run specific test module
pytest tests/unit/test_document_processing.py -v

# Install test dependencies
pip install -r requirements-test.txt

# Run integration tests (includes RAG question-answering evaluation)
pytest tests/integration/ --run-integration -v
```

### Running Individual Components
Most Python files have a `main()` function and can be executed directly:
- `python basic_chain.py` - Test basic LangChain setup
- `python ensemble.py` - Test ensemble retriever with Russell's "Problems of Philosophy"
- `python rag_chain.py` - Test RAG chain functionality
- `python vector_store.py` - Test vector database creation

### Running All Examples
```bash
./run_all_mains.sh
```
This script finds all Python files with `main()` functions (excluding streamlit_app.py) and runs them sequentially.

### Streamlit App
```bash
streamlit run streamlit_app.py
```

## Architecture Overview

This is a LangChain-based RAG (Retrieval-Augmented Generation) application with multiple retrieval strategies.

### Core Components

**Data Pipeline:**
- `local_loader.py` - Loads local text files from `data/` directory
- `remote_loader.py` - Downloads and processes web pages and remote documents  
- `splitter.py` - Splits documents into chunks for processing
- `vector_store.py` - Creates Chroma vector database with OpenAI embeddings

**Retrieval Systems:**
- `ensemble.py` - Combines BM25 (keyword-based) and vector similarity retrieval
- `rag_chain.py` - Basic RAG chain implementation
- `full_chain.py` - Complete chain with memory and conversation handling
- `memory.py` - Chat memory management
- `filter.py` - Document filtering and processing utilities

**Applications:**
- `streamlit_app.py` - Main Streamlit web interface
- `basic_chain.py` - Simple LangChain examples

### Data Sources
The application loads text files from the `data/` directory and can process various document formats (PDF, web pages, etc.). Example data includes nutrition information, meal plans, and recipes.

### Key Patterns
- Uses ensemble retrieval combining BM25 and vector similarity (50/50 weighting)
- Implements conversation memory with Streamlit integration
- All vector operations use OpenAI's `text-embedding-3-small` model
- Vector database persists to `store/` directory
- No dedicated test framework - verification through individual main functions

## Important Notes
- Dependencies are pinned to specific versions due to compatibility issues between LangChain and Streamlit
- Uses ChromaDB for vector storage with rate limiting via `EmbeddingProxy`
- Set `TOKENIZERS_PARALLELISM=false` to suppress parallel tokenizer warnings