"""RAG evaluation with RAGAS: Faithfulness, Answer Relevancy, Context Precision and Context Recall.

Context precision and recall need the correct answers in testset.csv (column "reference").
Run from the project folder:
    uv run --python 3.11 --with-requirements requirements.txt --with ragas==0.4.4 python evaluate_rag.py
"""
import os
import uuid

import pandas as pd
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)

# Reuse the exact agent, LLM and embedding model the web app uses.
from app import agent, chatModel, embeddings, retriever

# Edit this list to test other questions. Emergency/unsafe questions are skipped
# below because the guardrail answers them without retrieving any chunks.
QUESTIONS = [
    "What are the clinic timings?",
    "What is the consultation fee?",
    "Is Dr. Meera available on Sunday?",
    "How long should I fast before a blood sugar test?",
    "What is the medicine refill policy?",
]
# Prefer the hand-checked test set (questions + correct answers) when it exists.
REFERENCES = {}
if os.path.exists("testset.csv"):
    testset = pd.read_csv("testset.csv")
    QUESTIONS = testset["user_input"].tolist()
    if "reference" in testset:
        REFERENCES = dict(zip(testset["user_input"], testset["reference"]))

samples = []
for q in QUESTIONS:
    # New thread per question so earlier answers don't leak in as conversation history.
    state = agent.invoke(
        {"messages": [("user", q)]},
        config={"configurable": {"thread_id": str(uuid.uuid4())}},
    )
    context = state.get("context")
    answer = state["messages"][-1].content
    if not context or context == "NO_CONTEXT":
        print(f"SKIPPED (no retrieval, route={state.get('route')}): {q}")
        continue
    # Context precision scores each chunk and its rank, so get the top-4 chunks as a list from the
    # same retriever, and check they are exactly what the agent joined and sent to the LLM.
    chunks = [d.page_content for d in retriever.invoke(q)]
    if "\n\n".join(chunks) != context:
        print(f"WARNING: retriever chunks differ from the agent's context for: {q}")
    samples.append(SingleTurnSample(
        user_input=q, retrieved_contexts=chunks, response=answer, reference=REFERENCES.get(q),
    ))

if not samples:
    raise SystemExit("No questions reached retrieval; nothing to evaluate.")

# strictness=1: Groq rejects requests for several completions at once (n > 1).
METRICS = [Faithfulness(), ResponseRelevancy(strictness=1)]
if REFERENCES:  # these two compare the retrieved chunks with the correct answer
    METRICS += [LLMContextPrecisionWithReference(), LLMContextRecall()]

result = evaluate(
    dataset=EvaluationDataset(samples=samples),
    metrics=METRICS,
    llm=LangchainLLMWrapper(chatModel),
    embeddings=LangchainEmbeddingsWrapper(embeddings),
    run_config=RunConfig(max_workers=2, timeout=180),  # low concurrency to stay under Groq rate limits
)

df = result.to_pandas()
print(df[["user_input"] + [m.name for m in METRICS]].to_string())
print("\nAverages:", result)
df.to_csv("evaluation_results.csv", index=False)
print("Saved per-question results to evaluation_results.csv")
