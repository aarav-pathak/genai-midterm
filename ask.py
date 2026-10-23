import os
import sys
import warnings
from dotenv import load_dotenv

# Suppress warnings for clean output
warnings.filterwarnings("ignore")

from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# Setup API Key & Model Configuration
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("Error: GEMINI_API_KEY is not set.")
    sys.exit(1)

model_name = os.getenv("MODEL_NAME", "gemini-3.5-flash")

# 1. Connect to existing Chroma database in "db"
# Use requested models/embedding-001 with fallback to gemini-embedding-2 / gemini-embedding-001
chosen_embed_model = "models/embedding-001"
try:
    test_emb = GoogleGenerativeAIEmbeddings(model=chosen_embed_model, google_api_key=api_key)
    test_emb.embed_query("probe")
except Exception:
    chosen_embed_model = "models/gemini-embedding-2"
    try:
        test_emb = GoogleGenerativeAIEmbeddings(model=chosen_embed_model, google_api_key=api_key)
        test_emb.embed_query("probe")
    except Exception:
        chosen_embed_model = "models/gemini-embedding-001"

embeddings = GoogleGenerativeAIEmbeddings(
    model=chosen_embed_model,
    google_api_key=api_key,
)

vector_store = Chroma(
    persist_directory="db",
    embedding_function=embeddings,
)

# 2. Retriever fetching top k=5 relevant chunks
retriever = vector_store.as_retriever(search_kwargs={"k": 5})

# Initialize LLM with temperature=0.0 for strict factual answering
# Supports automatic fallback across fast models with available quota
def create_llm():
    primary_model = os.getenv("MODEL_NAME", "gemini-3.1-flash-lite")
    return ChatGoogleGenerativeAI(
        model=primary_model,
        google_api_key=api_key,
        temperature=0.0,
    )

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

# 5. Exported reusable function for FastAPI and external scripts
def ask_hr_question(question: str, history: list = None) -> str:
    """Answers an HR policy question grounded strictly in retrieved PDF context."""
    if history is None:
        history = []

    retrieved_docs = retriever.invoke(question)
    context_str = format_chunks_with_sources(retrieved_docs)

    try:
        answer = chain.invoke({
            "context": context_str,
            "question": question,
            "history": history,
        })
        return answer.strip()
    except Exception as e:
        # Fallback to secondary model if primary model experiences 429 quota or spike
        fallback_llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            google_api_key=api_key,
            temperature=0.0,
        )
        fallback_chain = prompt | fallback_llm | parser
        answer = fallback_chain.invoke({
            "context": context_str,
            "question": question,
            "history": history,
        })
        return answer.strip()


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
