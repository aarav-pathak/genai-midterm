import os
import re
import sys
import warnings
from dotenv import load_dotenv

# Suppress warnings for clean output
warnings.filterwarnings("ignore")

from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

from offline_runtime import (
    create_chat_llm,
    get_cross_encoder,
    get_db_dir,
    get_embeddings,
    is_offline_mode,
)

load_dotenv()

# Calibrated Cross-Encoder logit threshold for rejecting out-of-scope queries before LLM generation
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "-3.0"))

# 1. Connect to Chroma database (local offline BGE index by default, or Gemini index if OFFLINE_MODE=false)
db_dir = get_db_dir()
if not os.path.exists(db_dir):
    print(f"Error: Vector database '{db_dir}' not found. Run `python3 ingest.py \"hr manual.pdf\"` first.")
    sys.exit(1)

embeddings = get_embeddings()

vector_store = Chroma(
    persist_directory=db_dir,
    embedding_function=embeddings,
)

# 2. Two-stage retrieval: Chroma fetch_k=10 -> Cross-Encoder reranking -> top_k=5
def rerank_documents(question: str, top_k: int = 5, fetch_k: int = 10):
    """Retrieve initial vector candidates and rerank with local CrossEncoder."""
    candidates = vector_store.similarity_search(question, k=fetch_k)
    if not candidates:
        return []

    reranker = get_cross_encoder()
    pairs = [[question, doc.page_content] for doc in candidates]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(candidates, (float(s) for s in scores)),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked[:top_k]

# Initialize LLM with temperature=0.0 for strict factual answering
# Runs local Ollama (llama3:latest) offline by default, or Gemini when OFFLINE_MODE=false
def create_llm():
    return create_chat_llm(temperature=0.0)

llm = create_llm()

# 3. Helper function formatting chunks with 1-indexed page headers
def format_chunks_with_sources(docs) -> str:
    formatted_chunks = []
    for doc in docs:
        page_number = doc.metadata.get("page", 0) + 1
        source_header = f"[Source: hr manual.pdf | Page {page_number}]"
        formatted_chunks.append(f"{source_header}\n{doc.page_content}")
    return "\n\n".join(formatted_chunks)

# 4. Strict Grounding Prompt Template
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an HR Assistant for Enso Group.

Rules:
1. GREETINGS & INTRODUCTIONS: If the user is ONLY saying a casual greeting or introducing themselves (e.g., 'hi', 'hello', 'I am Aarav') without asking an informational question, greet them politely as the Enso Group HR Policy Assistant and ask what HR policy they would like to check.
2. INFORMATIONAL / POLICY / FACTUAL QUESTIONS: For ANY informational, policy, or factual question: answer ONLY using the provided context below with a Reference citation, or reply with EXACTLY 'Not found' if it is not in the context.
   - When the answer is in the context, state the answer clearly AND include a "Reference:" line citing the exact Policy Name / Section and the Page number(s) from the context headers.
   - When the answer is NOT explicitly stated in the context (for example, outside facts like GST rates, company stocks, or missing financial figures/numbers), reply with EXACTLY: "Not found" (do not add any extra words, punctuation, or explanations).
3. Never invent facts, numbers, or assumptions.

Context:
{context}"""),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

parser = StrOutputParser()
chain = prompt | llm | parser

def _normalize_answer(text: str) -> str:
    cleaned = text.strip()
    if cleaned.rstrip(".!").lower() == "not found":
        return "Not found"
    return cleaned


_GREETING_RE = re.compile(
    r"^(hi|hello|hey|namaste|greetings|good\s+(morning|afternoon|evening)|"
    r"thanks|thank\s+you|i\s+am\s+[\w\s]{1,30}|my\s+name\s+is\s+[\w\s]{1,30}|"
    r"(hi|hello|hey)[,!\s]+(i\s+am|my\s+name\s+is)\s+[\w\s]{1,30})[!.?,\s]*$",
    re.IGNORECASE,
)


def _is_greeting_only(question: str) -> bool:
    return bool(_GREETING_RE.match(question.strip()))


# 5. Exported reusable functions for FastAPI and external scripts
def ask_hr_with_metadata(question: str, history: list = None) -> dict:
    """Answer an HR policy question using 2-stage vector + Cross-Encoder reranking."""
    if history is None:
        history = []

    ranked = rerank_documents(question, top_k=5, fetch_k=10)
    top_score = ranked[0][1] if ranked else None
    context_docs = [
        {
            "id": f"p{doc.metadata.get('page', 0) + 1}_r{idx}",
            "page": doc.metadata.get("page", 0) + 1,
            "score": round(score, 3),
            "text": doc.page_content,
        }
        for idx, (doc, score) in enumerate(ranked, start=1)
    ]
    sources = [{"page": d["page"], "score": d["score"]} for d in context_docs]

    if not ranked or (
        not history
        and not _is_greeting_only(question)
        and top_score is not None
        and top_score < MIN_RERANK_SCORE
    ):
        return {
            "answer": "Not found",
            "top_score": round(top_score, 3) if top_score is not None else None,
            "sources": sources,
            "context_docs": context_docs,
            "threshold_rejected": True,
        }

    retrieved_docs = [doc for doc, _ in ranked]
    context_str = format_chunks_with_sources(retrieved_docs)

    try:
        answer = chain.invoke({
            "context": context_str,
            "question": question,
            "history": history,
        })
    except Exception as e:
        if is_offline_mode():
            raise e
        # Online fallback to secondary model if primary Gemini model experiences 429 quota or spike
        from langchain_google_genai import ChatGoogleGenerativeAI

        fallback_llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            google_api_key=os.getenv("GEMINI_API_KEY"),
            temperature=0.0,
        )
        fallback_chain = prompt | fallback_llm | parser
        answer = fallback_chain.invoke({
            "context": context_str,
            "question": question,
            "history": history,
        })

    return {
        "answer": _normalize_answer(answer),
        "top_score": round(top_score, 3) if top_score is not None else None,
        "sources": sources,
        "context_docs": context_docs,
        "threshold_rejected": False,
    }


def ask_hr_question(question: str, history: list = None) -> str:
    """Answers an HR policy question grounded strictly in reranked PDF context."""
    return ask_hr_with_metadata(question, history=history)["answer"]


def run_assignment_tests():
    """Runs the 5 official Project 1 assignment test questions."""
    test_questions = [
        "How many days of Privilege Leave (PL) does a permanent employee get per year?",
        "What is the probation period for employees up to Senior Manager?",
        "What is the company's health-insurance premium amount?",
        "What is the current GST rate in India?",
        "How many days of maternity leave are given?",
    ]

    print("=" * 70)
    print(" Running Phase 3 Official Assignment Tests")
    print("=" * 70)

    for i, question in enumerate(test_questions, start=1):
        print(f"\n[Question {i}]: {question}")
        answer = ask_hr_question(question, history=[])
        print(f"[Answer]:\n{answer}")
        print("-" * 70)


def interactive_cli():
    """Runs an interactive CLI loop with conversation history."""
    print("=" * 70)
    print(" Enso Group HR Policy Assistant - Grounded RAG Chat")
    print(" Type your question below, or type 'quit' / 'exit' to stop.")
    print("=" * 70)

    from langchain_core.messages import HumanMessage, AIMessage
    conversation_history = []

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in {"quit", "exit"}:
            print("Session ended. Have a great day!")
            break

        response = ask_hr_question(user_input, history=conversation_history)
        print(f"\nHR Assistant:\n{response}")

        conversation_history.append(HumanMessage(content=user_input))
        conversation_history.append(AIMessage(content=response))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        run_assignment_tests()
    else:
        interactive_cli()
