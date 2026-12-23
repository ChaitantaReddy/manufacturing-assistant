# Manufacturing Engineering Assistant
An agent that answers shop-floor questions from work instructions and nonconformance records.
All documents and records are fictional.

**How it works:** a local LLM (Ollama) chooses between two tools (TF-IDF document search and a record filter),
reads the results and answers. FastAPI exposes it as a REST API.

## Run
    pip install -r requirements.txt
    ollama pull qwen2.5:3b
    python -m uvicorn api:app --reload     # open http://127.0.0.1:8000/docs
    python -m pytest

## Limitations
Small sample data, keyword-based retrieval, no authentication. LLM answers can be wrong: check the source.
