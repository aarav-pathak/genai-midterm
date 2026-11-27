import os
import re
import sys
import time
import shutil
import warnings
from dotenv import load_dotenv

# Suppress warnings for cleaner terminal output
warnings.filterwarnings("ignore")

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from offline_runtime import get_db_dir, get_embeddings, is_offline_mode

load_dotenv()


def clean_text(text: str) -> str:
    """Strip PDF control glyphs and normalize repeated whitespace while keeping paragraphs."""
    text = text.replace("\u0502", "- ")
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main():
    # 1. Accept PDF path via CLI argument (default to "hr manual.pdf")
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
    else:
        pdf_path = "hr manual.pdf"

    # Support filename variations (spaces vs underscores)
    if not os.path.exists(pdf_path):
        alt_path = pdf_path.replace(" ", "_") if " " in pdf_path else pdf_path.replace("_", " ")
        if os.path.exists(alt_path):
            pdf_path = alt_path

    if not os.path.exists(pdf_path):
        print(f"Error: PDF file '{pdf_path}' not found.")
        sys.exit(1)

    # 2. Delete existing vector database folder to ensure a clean index
    db_dir = get_db_dir()
    if os.path.exists(db_dir):
        print(f"Removing existing vector database at ./{db_dir}...")
        shutil.rmtree(db_dir)

    # 3. Load the PDF, validate selectable text, and clean control artifacts
    print(f"Loading '{pdf_path}'...")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    if not any(doc.page_content.strip() for doc in documents):
        print("Error: No selectable text was extracted. Scanned PDFs require OCR first.")
        sys.exit(1)

    for doc in documents:
        doc.page_content = clean_text(doc.page_content)
    print(f"Loaded and cleaned {len(documents)} pages")

    # 4. Split documents using RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = [c for c in splitter.split_documents(documents) if c.page_content.strip()]
    if not chunks:
        print("Error: No non-empty chunks were created.")
        sys.exit(1)
    print(f"Split into {len(chunks)} chunks")

    # 5. Initialize embeddings (offline local HuggingFace by default; Gemini if OFFLINE_MODE=false)
    offline = is_offline_mode()
    print(f"Mode: {'OFFLINE (local BGE embeddings)' if offline else 'ONLINE (Google Gemini embeddings)'}")
    embeddings = get_embeddings()

    # 6. Store embedded chunks locally in ChromaDB (cosine distance space)
    print(f"Embedding and storing chunks into ./{db_dir} vector database...")
    if offline:
        Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=db_dir,
            collection_metadata={"hnsw:space": "cosine"},
        )
    else:
        batch_size = 40
        vector_store = None

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            success = False
            retries = 0

            while not success and retries < 5:
                try:
                    if vector_store is None:
                        vector_store = Chroma.from_documents(
                            documents=batch,
                            embedding=embeddings,
                            persist_directory=db_dir,
                        )
                    else:
                        vector_store.add_documents(documents=batch)
                    success = True
                    print(f"  Indexed chunks {i + 1} to {min(i + batch_size, len(chunks))} of {len(chunks)}...")
                    # Small pause to respect free-tier per-minute quotas
                    time.sleep(2)
                except Exception as e:
                    err_msg = str(e)
                    if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                        retries += 1
                        print(f"  Rate limit encountered. Waiting 20 seconds before retry (attempt {retries}/5)...")
                        time.sleep(20)
                    else:
                        raise e

    print(f"Successfully saved all {len(chunks)} chunks to ./{db_dir}")


if __name__ == "__main__":
    main()
