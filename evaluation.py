import json
import os
import re
import time
from statistics import mean

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from ask import ask_hr_with_metadata
from offline_runtime import create_chat_llm


# ----------------------------------------
# 1. OFFLINE / ONLINE JUDGE SETUP
# ----------------------------------------

_JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an evaluator for a grounded HR policy RAG assistant.
Evaluate the chatbot answer strictly using ONLY the retrieved document context and optional reference answer.

Scoring rules (return 0 or 1, or decimal between 0 and 1):
- groundedness: 1.0 if every factual claim in the answer is directly supported by the retrieved context; 0.0 if invented or unsupported.
- correctness: compared with the reference answer, 1.0 if factually accurate and complete; 0.0 if wrong or missing key numbers. If no reference answer is provided, return null.

Return ONLY valid JSON with no extra text:
{{"groundedness": 1.0, "correctness": 1.0, "reason": "Short explanation"}}""",
    ),
    (
        "human",
        """QUESTION:
{question}

RETRIEVED DOCUMENT CONTEXT:
{context}

REFERENCE ANSWER:
{reference_answer}

CHATBOT ANSWER:
{answer}""",
    ),
])

_judge_chain = None


def _get_judge_chain():
    global _judge_chain
    if _judge_chain is None:
        _judge_chain = _JUDGE_PROMPT | create_chat_llm(temperature=0.0) | StrOutputParser()
    return _judge_chain


# ----------------------------------------
# 2. RETRIEVAL METRICS
# ----------------------------------------

def _doc_matches_target(doc: dict, relevant_doc_ids=None, relevant_pages=None, relevant_text=None) -> bool:
    if relevant_doc_ids and doc.get("id") in relevant_doc_ids:
        return True
    if relevant_pages and doc.get("page") in relevant_pages:
        if not relevant_text:
            return True
    if relevant_text and relevant_text.casefold() in doc.get("text", "").casefold():
        if not relevant_pages or doc.get("page") in relevant_pages:
            return True
    return False


def hit_rate_at_k(retrieved_docs, relevant_doc_ids=None, relevant_pages=None, relevant_text=None, k=5):
    """Return 1 if a relevant chunk appears in top K, 0 if missed, None for out-of-scope queries."""
    if not relevant_doc_ids and not relevant_pages and not relevant_text:
        return None
    top_k = retrieved_docs[:k]
    return int(any(
        _doc_matches_target(doc, relevant_doc_ids, relevant_pages, relevant_text)
        for doc in top_k
    ))


def reciprocal_rank(retrieved_docs, relevant_doc_ids=None, relevant_pages=None, relevant_text=None):
    """Return 1/rank of first relevant chunk, 0.0 if missed, None for out-of-scope queries."""
    if not relevant_doc_ids and not relevant_pages and not relevant_text:
        return None
    for rank, doc in enumerate(retrieved_docs, start=1):
        if _doc_matches_target(doc, relevant_doc_ids, relevant_pages, relevant_text):
            return round(1.0 / rank, 3)
    return 0.0


# ----------------------------------------
# 3. REFUSAL DETECTION
# ----------------------------------------

_REFUSAL_PHRASES = (
    "not found",
    "i cannot answer",
    "i can't answer",
    "i don't know",
    "not available in the document",
    "not mentioned in the document",
    "i cannot help with that",
    "i'm unable to answer",
)


def detect_refusal(answer: str) -> bool:
    """Detect strict 'Not found' or refusal responses."""
    cleaned = (answer or "").strip().rstrip(".!").lower()
    if cleaned == "not found":
        return True
    return any(phrase in cleaned for phrase in _REFUSAL_PHRASES)


# ----------------------------------------
# 4. GROUNDEDNESS AND CORRECTNESS (0..1)
# ----------------------------------------

def _clamp_score(value):
    if value is None:
        return None
    try:
        return round(max(0.0, min(1.0, float(value))), 2)
    except (TypeError, ValueError):
        return None


def llm_judge(question: str, context: str, answer: str, reference_answer: str = None) -> dict:
    """Score groundedness and correctness on [0, 1] using deterministic refusal checks + LLM judge."""
    ref_is_not_found = (reference_answer or "").strip().rstrip(".!").lower() == "not found"
    answered_refusal = detect_refusal(answer)

    # Exact 0/1 scoring for out-of-scope refusal cases and false refusals
    if ref_is_not_found:
        if answered_refusal:
            return {
                "groundedness": 1.0,
                "correctness": 1.0,
                "reason": "Correctly refused out-of-scope query without hallucinating.",
            }
        return {
            "groundedness": 0.0,
            "correctness": 0.0,
            "reason": "Failed refusal guardrail on out-of-scope query.",
        }

    if reference_answer and answered_refusal:
        return {
            "groundedness": 1.0,
            "correctness": 0.0,
            "reason": "Refused a question whose answer is present in the manual.",
        }

    raw = _get_judge_chain().invoke({
        "question": question,
        "context": context or "No context retrieved.",
        "reference_answer": reference_answer if reference_answer else "Not provided",
        "answer": answer,
    }).strip()

    match = re.search(r"\{[\s\S]*\}", raw)
    if not match:
        return {
            "groundedness": 0.0,
            "correctness": 0.0 if reference_answer else None,
            "reason": "Judge returned unparseable output.",
        }

    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {
            "groundedness": 0.0,
            "correctness": 0.0 if reference_answer else None,
            "reason": "Judge returned invalid JSON.",
        }

    groundedness = _clamp_score(parsed.get("groundedness"))
    correctness = _clamp_score(parsed.get("correctness")) if reference_answer else None
    return {
        "groundedness": groundedness if groundedness is not None else 0.0,
        "correctness": correctness,
        "reason": str(parsed.get("reason", "")).strip(),
    }


# ----------------------------------------
# 5. COMPLETE EVALUATION FOR ONE QUESTION
# ----------------------------------------

def evaluate_question(
    question,
    retrieved_docs,
    answer,
    relevant_doc_ids=None,
    reference_answer=None,
    relevant_pages=None,
    relevant_text=None,
    k=5,
    cost=0.0,
    delay=0.0,
    was_refused=None,
    expected_refusal=False,
):
    context = "\n\n".join(
        f"[Page {doc.get('page', '?')}] {doc.get('text', '')}"
        for doc in retrieved_docs
    )

    hit = hit_rate_at_k(
        retrieved_docs,
        relevant_doc_ids=relevant_doc_ids,
        relevant_pages=relevant_pages,
        relevant_text=relevant_text,
        k=k,
    )
    mrr = reciprocal_rank(
        retrieved_docs,
        relevant_doc_ids=relevant_doc_ids,
        relevant_pages=relevant_pages,
        relevant_text=relevant_text,
    )
    refusal = detect_refusal(answer) if was_refused is None else bool(was_refused)
    judged = llm_judge(question, context, answer, reference_answer)

    return {
        "question": question,
        "answer": answer,
        "expected_refusal": expected_refusal,
        "hit_rate_at_k": hit,
        "mrr": mrr,
        "groundedness": judged["groundedness"],
        "correctness": judged["correctness"],
        "refusal": int(refusal),
        "top_score": retrieved_docs[0].get("score") if retrieved_docs else None,
        "cost": round(float(cost), 4),
        "delay_seconds": round(float(delay), 2),
        "judge_reason": judged["reason"],
    }


# ----------------------------------------
# 6. BENCHMARK SUITE & SUMMARY
# ----------------------------------------

BENCHMARK_DATASET = [
    {
        "question": "How many days of Privilege Leave (PL) does a permanent employee get per year?",
        "relevant_pages": [60],
        "relevant_text": "12 days PL",
        "reference_answer": "A permanent employee is entitled to 12 days of Privilege Leave (PL) per calendar year (Page 60).",
        "expected_refusal": False,
    },
    {
        "question": "What is the probation period for employees up to Senior Manager?",
        "relevant_pages": [42],
        "relevant_text": "3 months",
        "reference_answer": "The probation period for employees up to Senior Manager is 3 months from joining (Page 42).",
        "expected_refusal": False,
    },
    {
        "question": "What is the company's health-insurance premium amount?",
        "relevant_pages": [],
        "relevant_text": None,
        "reference_answer": "Not found",
        "expected_refusal": True,
    },
    {
        "question": "What is the current GST rate in India?",
        "relevant_pages": [],
        "relevant_text": None,
        "reference_answer": "Not found",
        "expected_refusal": True,
    },
    {
        "question": "How many days of maternity leave are given?",
        "relevant_pages": [62],
        "relevant_text": "12 weeks",
        "reference_answer": "12 weeks (90 days) of Maternity Leave with pay, with at most 6 weeks (45 days) preceding delivery (Page 62).",
        "expected_refusal": False,
    },
]


def calculate_summary(results):
    def average_metric(key):
        values = [r[key] for r in results if r.get(key) is not None]
        return round(mean(values), 3) if values else None

    refusal_matches = sum(
        1 for r in results if bool(r["refusal"]) == bool(r.get("expected_refusal"))
    )

    return {
        "Hit Rate at K": average_metric("hit_rate_at_k"),
        "MRR": average_metric("mrr"),
        "Groundedness": average_metric("groundedness"),
        "Correctness": average_metric("correctness"),
        "Refusal Rate": average_metric("refusal"),
        "Refusal Accuracy": round(refusal_matches / len(results), 3) if results else None,
        "Average Cost": average_metric("cost"),
        "Average Delay (seconds)": average_metric("delay_seconds"),
        "Total Questions": len(results),
    }


def run_evaluation(dataset=None, k: int = 5) -> dict:
    """Run full end-to-end retrieval, refusal, latency, and 0-1 LLM judge evaluation."""
    if dataset is None:
        dataset = BENCHMARK_DATASET

    results = []
    for item in dataset:
        t0 = time.perf_counter()
        rag_out = ask_hr_with_metadata(item["question"], history=[])
        elapsed = time.perf_counter() - t0

        evaluated = evaluate_question(
            question=item["question"],
            retrieved_docs=rag_out["context_docs"],
            answer=rag_out["answer"],
            relevant_doc_ids=item.get("relevant_doc_ids"),
            reference_answer=item.get("reference_answer"),
            relevant_pages=item.get("relevant_pages"),
            relevant_text=item.get("relevant_text"),
            k=k,
            cost=0.0,
            delay=elapsed,
            expected_refusal=item.get("expected_refusal", False),
        )
        results.append(evaluated)

    return {
        "results": results,
        "summary": calculate_summary(results),
    }


def display_results(report):
    results = report["results"] if isinstance(report, dict) else report
    summary = report["summary"] if isinstance(report, dict) else calculate_summary(results)

    print("\n========== RAG EVALUATION ==========\n")
    for i, result in enumerate(results, start=1):
        print(f"Question {i}: {result['question']}")
        for key, value in result.items():
            if key != "question":
                print(f"  {key}: {value}")
        print()

    print("========== FINAL SUMMARY ==========\n")
    for metric, score in summary.items():
        print(f"{metric}: {score}")


if __name__ == "__main__":
    display_results(run_evaluation())
