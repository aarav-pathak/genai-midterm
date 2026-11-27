# Enso Group — Offline HR Policy RAG Assistant

An offline-first Retrieval-Augmented Generation (RAG) assistant grounded strictly in the official **Enso Group HR Policy Manual (79 pages)**. Runs locally using **LangChain**, **ChromaDB**, **BAAI/bge-small-en-v1.5**, **Cross-Encoder Reranking (`ms-marco-MiniLM-L-6-v2`)**, **Ollama (`llama3:latest`)**, **Faster-Whisper**, **macOS Speech (`say`)**, and **FastAPI**, paired with a single-file frosted glass web UI.

---

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion ["1. Document Cleaning & Local Ingestion (ingest.py)"]
        A["hr manual.pdf (79 pages)"] --> B["PyPDFLoader + Text Validation & Cleaning"]
        B --> C["RecursiveCharacterTextSplitter<br/>(chunk_size=1000, overlap=200)"]
        C --> D["BAAI/bge-small-en-v1.5<br/>(local HuggingFace cache)"]
        D --> E[("ChromaDB Cosine Store<br/>(./db_offline)")]
    end

    subgraph Retrieval ["2. Two-Stage Retrieval & Reranking (ask.py)"]
        F["User Question"] --> G["Chroma Top-10 Vector Candidates"]
        E -.-> G
        G --> H["Cross-Encoder Reranker<br/>(ms-marco-MiniLM-L-6-v2 -> Top-5)"]
        H --> I{"Top Score >= MIN_RERANK_SCORE?"}
        I -- "No (out-of-scope)" --> J["Immediate 'Not found'"]
        I -- "Yes" --> K["Strict Grounding Prompt + History"]
        K --> L["Ollama llama3:latest (temperature=0.0)"]
        L --> M["Grounded Answer + Reference"]
    end

    subgraph Interface ["3. Offline Web & Voice (server.py + index.html)"]
        N["Browser Mic (MediaRecorder)"] -->|"POST /stt"| O["Faster-Whisper tiny.en"]
        O --> F
        M -->|"POST /ask"| P["Frosted Glass Web UI (index.html)"]
        M -->|"POST /tts"| Q["macOS say + afconvert (WAV)"]
    end
```

---

## Technical Stack

- **Runtime Helper**: `offline_runtime.py` (`OFFLINE_MODE=true` by default; set `OFFLINE_MODE=false` to use cloud Gemini/ElevenLabs keys from `.env`)
- **PDF Validation & Cleaning (`ingest.py`)**: Verifies selectable text, strips PDF control glyphs, and preserves section breaks
- **Local Embeddings**: `BAAI/bge-small-en-v1.5` (`384`-dim, `local_files_only=True`) stored in `./db_offline` (cosine distance)
- **Two-Stage Reranker (`ask.py`)**: Retrieves top `10` candidates from ChromaDB and reranks to top `5` with `cross-encoder/ms-marco-MiniLM-L-6-v2` (`local_files_only=True`) with a calibrated `MIN_RERANK_SCORE` (`-3.0`) guardrail
- **Local LLM**: Ollama (`llama3:latest` on `http://127.0.0.1:11434`, auto-started when needed)
- **Local Voice Input (`POST /stt`)**: Browser `MediaRecorder` + `ffmpeg` + `Systran/faster-whisper-tiny.en` (`int8`)
- **Local Voice Output (`POST /tts`)**: macOS `say` (`OFFLINE_TTS_VOICE=Aman`) + `afconvert` (`audio/wav`), with browser `speechSynthesis` fallback
- **Evaluation (`evaluation.py`)**: Measures `Hit Rate@5` retrieval accuracy and out-of-scope guardrail rejection

---

## Setup and Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Index the HR Policy Manual (Offline)

```bash
python3 ingest.py "hr manual.pdf"
```

### 3. Evaluate Retrieval & Run CLI Tests

```bash
# Measure Hit Rate@5 and guardrail rejection
python3 evaluation.py

# Run the 5 official groundedness verification questions
python3 ask.py --test

# Interactive RAG CLI
python3 ask.py

# Phase 1 memory-only chatbot
python3 chatbot_memory.py
```

### 4. Launch the Local Web Server

```bash
uvicorn server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.
