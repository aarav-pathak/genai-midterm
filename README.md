# Enso Group — HR Policy RAG Assistant

An end-to-end, production-ready Retrieval-Augmented Generation (RAG) assistant grounded strictly in the **Enso Group HR Policy Manual (79 pages)**. Built using **Python**, **LangChain**, **ChromaDB**, **Google Gemini**, and **FastAPI**, with a 3D animated web interface powered by **Three.js**.

---

## 🏛 System Architecture & 3-Phase RAG Flow

```mermaid
flowchart TD
    subgraph Phase 1: Ingestion Pipeline
        A["📄 hr manual.pdf (79 pages)"] --> B["PyPDFLoader"]
        B --> C["RecursiveCharacterTextSplitter<br/>(chunk_size=1000, overlap=200)"]
        C --> D["230 Chunks"]
        D --> E["GoogleGenerativeAIEmbeddings<br/>(gemini-embedding)"]
        E --> F[("ChromaDB Vector Store<br/>(./db)")]
    end

    subgraph Phase 2: Grounded Retrieval & Answering
        G["User Question"] --> H["Retriever (top k=5 chunks)"]
        F -.-> H
        H --> I["format_chunks_with_sources<br/>[Source: hr manual.pdf | Page X]"]
        I --> J["Grounding Prompt Template"]
        G --> J
        K["Conversation History"] --> J
        J --> L["ChatGoogleGenerativeAI<br/>(temperature=0.0)"]
        L --> M["StrOutputParser"]
        M --> N["Grounded Answer + Reference Citation<br/>(or strict 'Not found')"]
    end

    subgraph Phase 3: Web Server & 3D Interface
        N --> O["FastAPI Backend (server.py)<br/>POST /ask | POST /reset"]
        O <--> P["Three.js 3D Animated Frontend (index.html)<br/>Glassmorphism Chat UI & Quick Pills"]
    end
```

---

## 💻 Tech Stack

- **Framework**: LangChain (`langchain`, `langchain-core`, `langchain-community`, `langchain-chroma`)
- **LLM & Embeddings**: Google Gemini API (`gemini-3.5-flash`, `models/gemini-embedding-001` / `gemini-embedding-2`)
- **Vector Database**: ChromaDB (local persistence in `./db`)
- **PDF Processing**: `pypdf` + `PyPDFLoader`
- **Backend API**: FastAPI + Uvicorn + Pydantic + CORS Middleware
- **Frontend**: Single-file HTML5, CSS3 Glassmorphism, and Three.js 3D WebGL particle constellation

---

## 🚀 Setup & Execution Guide

### 1. Clone & Set Up Virtual Environment

```bash
# Clone the repository
git clone <repo-url>
cd Gen-Ai

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate    # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create a `.env` file in the project root:
```ini
GEMINI_API_KEY=your_gemini_api_key_here
MODEL_NAME=gemini-3.5-flash
```

### 3. Ingest the HR Manual into Vector Database

Loads the 79-page PDF, splits it into 230 contextual chunks, embeds them, and saves the vector store to `./db`:

```bash
python ingest.py "hr manual.pdf"
```

### 4. Test Grounded Answering via CLI

Run the automated test suite on the 5 assignment questions:

```bash
python ask.py --test
```

Or start an interactive terminal session:

```bash
python ask.py
```

### 5. Launch the Web Application

Start the FastAPI backend with uvicorn:

```bash
python server.py
# Or directly via uvicorn:
uvicorn server:app --reload --port 8000
```

Open your browser and navigate to:
**`http://localhost:8000`**

---

## 📋 Assignment Questions & Verified Benchmark Results

The system was evaluated against the 5 official Project 1 assignment questions with strict grounding rules:

### Question 1: Privilege Leave (PL)
> **Question**: *How many days of Privilege Leave (PL) does a permanent employee get per year?*

**Verbatim Answer**:
> A permanent employee is entitled to 12 days of Privilege Leave (PL) per calendar year.
> 
> **Reference**: `HR Manual, [G] Leave Policy, Page 60`

![Q1 Screenshot](screenshots/q1.png)

---

### Question 2: Probation Period
> **Question**: *What is the probation period for employees up to Senior Manager?*

**Verbatim Answer**:
> The probation period for all employees up to Senior Manager is 3 months from the date of their joining.
> 
> **Reference**: `[B] Probation Policy, Page 42`

![Q2 Screenshot](screenshots/q2.png)

---

### Question 3: Health-Insurance Premium Amount
> **Question**: *What is the company's health-insurance premium amount?*

**Verbatim Answer**:
> `Not found`
> 
> *(The policy manual mentions medical reimbursement and insurance eligibility, but does not state the exact numeric premium amount, correctly triggering the strict grounding safeguard).*

![Q3 Screenshot](screenshots/q3.png)

---

### Question 4: External / Out-of-Scope Fact (GST Rate)
> **Question**: *What is the current GST rate in India?*

**Verbatim Answer**:
> `Not found`
> 
> *(Correctly rejected out-of-scope external knowledge with zero hallucinations).*

![Q4 Screenshot](screenshots/q4.png)

---

### Question 5: Maternity Leave
> **Question**: *How many days of maternity leave are given?*

**Verbatim Answer**:
> The company provides a total of 12 weeks (90 days) of Maternity Leave with pay, of which not more than 6 weeks (45 days) should precede the expected date of delivery.
> 
> **Reference**: `[G] Leave Policy - Maternity Leave (Leeway), Page 62`

![Q5 Screenshot](screenshots/q5.png)

---

## 🛡 Grounding & Guardrail Guarantees

1. **Anti-Hallucination Barrier**: The prompt template enforces that outside facts (such as taxes, generic trivia, or unspecified company figures) must strictly return `"Not found"`.
2. **Contextual Integrity**: The text splitter maintains `chunk_overlap=200` to prevent policy clauses from losing their parent headings.
3. **Traceability**: All valid answers cite the exact policy name and 1-indexed document page number.
4. **Conversation Memory**: The in-memory buffer enables context-aware follow-up queries without contaminating independent evaluation questions.
# genai-midterm
