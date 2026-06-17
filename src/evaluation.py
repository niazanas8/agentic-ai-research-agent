from .config import llm

def evaluate_answer(question: str, answer: str) -> str:
    prompt = f"""
You are an evaluator.

Question:
{question}

Answer:
{answer}

Evaluate the answer for:
1. Correctness
2. Relevance
3. Completeness

Return a short evaluation and a score out of 10.
"""

    response = llm.invoke(prompt)

    return response.content