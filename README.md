# Enso Group — HR Policy RAG Assistant

An end-to-end Retrieval-Augmented Generation (RAG) assistant grounded strictly in the official **Enso Group HR Policy Manual (79 pages)**. Built using **Python**, **LangChain**, **ChromaDB**, **Google Gemini**, and **FastAPI**, with a responsive dual-mode Voice and Text web interface powered by **Three.js**.

---

## System Architecture and RAG Workflow

```mermaid
flowchart TD
    subgraph Phase 1: Ingestion Pipeline
        A["hr manual.pdf (79 pages)"] --> B["PyPDFLoader"]
        B --> C["RecursiveCharacterTextSplitter<br/>(chunk_size=1000, overlap=200)"]
        C --> D["230 Document Chunks"]
        D --> E["GoogleGenerativeAIEmbeddings<br/>(models/embedding-001)"]
        E --> F[("ChromaDB Vector Store<br/>(./db)")]
    end

    subgraph Phase 2: Grounded Retrieval and Answering
        G["User Question"] --> H["Retriever (top k=5 chunks)"]
        F -.-> H
        H --> I["format_chunks_with_sources<br/>[Source: hr manual.pdf | Page X]"]
        I --> J["Strict Grounding Prompt Template"]
        G --> J
        K["Conversation History"] --> J
        J --> L["ChatGoogleGenerativeAI<br/>(temperature=0.0)"]
        L --> M["StrOutputParser"]
        M --> N["Grounded Answer + Reference Citation<br/>(or strict 'Not found')"]
    end

    subgraph Phase 3: Dual-Mode Voice and Text Interface
        N --> O["FastAPI Backend (server.py)<br/>POST /ask | POST /tts | POST /reset"]
        O <--> P["Web Interface (index.html)<br/>Floating Dock Navbar | 3D Neural Sphere Stage<br/>Speech-to-Text | Multi-Tier Neural TTS"]
    end
```

---

## Technical Specifications

- **Orchestration**: LangChain (`langchain-core`, `langchain-community`, `langchain-chroma`)
- **LLM and Embeddings**: Google Gemini API (`gemini-3.5-flash` / `gemini-3.1-flash-lite`, `models/embedding-001`)
- **Vector Database**: ChromaDB (persistent local store in `./db`)
- **PDF Extraction**: `pypdf` + `PyPDFLoader` (79 pages partitioned into 230 chunks with 200 character overlap)
- **Neural Voice Synthesis**: Multi-tier architecture:
  - Primary: ElevenLabs API (`eleven_flash_v2_5`)
  - Secondary fallback: Microsoft Edge-TTS (`en-IN-NeerjaNeural`)
  - Tertiary fallback: Google TTS (`gTTS` with `en-IN` localization)
  - Client failsafe: Browser Web Speech Synthesis
- **Speech Recognition**: HTML5 Web Speech API (`SpeechRecognition` / `webkitSpeechRecognition`, `lang='en-IN'`)
- **Backend API**: FastAPI with CORS middleware and Pydantic schema validation
- **Frontend**: Single-file HTML5/CSS3 glassmorphic design with Three.js 3D WebGL Holographic Neural Sphere

---

## Setup and Execution Guide

### 1. Clone Repository and Prepare Virtual Environment

```bash
git clone https://github.com/aarav-pathak/genai-midterm.git
cd genai-midterm

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate    # On Windows: .venv\Scripts\activate

# Install required packages
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create a `.env` file in the project root:
```ini
GEMINI_API_KEY=your_gemini_api_key_here
MODEL_NAME=gemini-3.1-flash-lite
ELEVENLABS_API_KEY=your_elevenlabs_api_key_here
ELEVENLABS_VOICE_ID=EXAVITQu4vr4xnSDxMaL
```

### 3. Ingest the HR Policy Manual

Process the 79-page PDF and populate the ChromaDB vector database:

```bash
python ingest.py "hr manual.pdf"
```

### 4. CLI Testing and Verification

Run the automated test suite on the 5 assignment questions:

```bash
python ask.py --test
```

Or start an interactive terminal session:

```bash
python ask.py
```

### 5. Start the Web Server

Launch the FastAPI backend with Uvicorn:

```bash
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

Navigate to:
`http://localhost:8000` (or open `index.html` via VS Code Live Server at `http://127.0.0.1:5500/index.html`)

---

## Assignment Questions and Benchmark Results

The system was evaluated against the 5 official Project 1 assignment test questions with strict grounding rules:

### Question 1: Privilege Leave (PL)
- **Question**: *How many days of Privilege Leave (PL) does a permanent employee get per year?*
- **Verbatim Answer**:
  > A permanent employee is entitled to 12 days of Privilege Leave (PL) per calendar year.
  > 
  > **Reference**: `HR Manual, [G] Leave Policy, Page 60`

<img width="499" height="818" alt="Screenshot 2026-10-23 at 4 20 56 PM" src="https://github.com/user-attachments/assets/0d6afcfe-abb8-4ff5-a284-d1c7c5d34a66" />


---

### Question 2: Probation Period
- **Question**: *What is the probation period for employees up to Senior Manager?*
- **Verbatim Answer**:
  > The probation period for all employees up to Senior Manager is 3 months from the date of their joining.
  > 
  > **Reference**: `[B] Probation Policy, Page 42`

<img width="593" height="450" alt="Screenshot 2026-10-23 at 4 21 24 PM" src="https://github.com/user-attachments/assets/cbc80b93-577e-45ab-a026-1a4182348648" />


---

### Question 3: Health-Insurance Premium Amount
- **Question**: *What is the company's health-insurance premium amount?*
- **Verbatim Answer**:
  > `Not found`
  > 
  > *(The policy manual covers medical benefits and insurance eligibility but does not state the exact numeric premium amount, correctly triggering the anti-hallucination guardrail).*

<img width="598" height="344" alt="Screenshot 2026-10-23 at 4 22 18 PM" src="https://github.com/user-attachments/assets/5d3ebfb0-b8a7-462b-9eb4-69c3c3770d37" />


---

### Question 4: External / Out-of-Scope Fact (GST Rate)
- **Question**: *What is the current GST rate in India?*
- **Verbatim Answer**:
  > `Not found`
  > 
  > *(Correctly rejected external general knowledge with zero hallucinations).*

<img width="661" height="298" alt="Screenshot 2026-10-23 at 4 22 42 PM" src="https://github.com/user-attachments/assets/8bf7e753-7ac9-45e0-9d89-7a03ab3e4df2" />


---

### Question 5: Maternity Leave
- **Question**: *How many days of maternity leave are given?*
- **Verbatim Answer**:
  > The company provides a total of 12 weeks (90 days) of Maternity Leave with pay, of which not more than 6 weeks (45 days) should precede the expected date of delivery.
  > 
  > **Reference**: `[G] Leave Policy - Maternity Leave (Leeway), Page 62`

<img width="622" height="355" alt="Screenshot 2026-10-23 at 4 23 21 PM" src="https://github.com/user-attachments/assets/04862d9f-d7b8-4fad-b277-7b692c5cba36" />


---

## Grounding and Anti-Hallucination Guarantees

1. **Anti-Hallucination Barrier**: The prompt template enforces that outside facts (such as taxes, external laws, or unstated figures) must strictly return `"Not found"`.
2. **Contextual Integrity**: The text splitter maintains `chunk_overlap=200` to prevent policy clauses from losing their parent headers.
3. **Traceability**: All valid answers cite the exact policy name/section and 1-indexed document page number.
4. **Conversation Memory**: In-memory message buffers allow natural follow-up queries without cross-contaminating benchmark evaluation questions.
