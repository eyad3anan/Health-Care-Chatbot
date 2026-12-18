"""Generate a RAGAS test set (questions + reference answers + reference contexts) from the PDFs in data/.

Run from the project folder:
    uv run --python 3.11 --with-requirements requirements.txt --with ragas==0.4.4 --with rapidfuzz python generate_testset.py
Review testset.csv by hand afterwards: generated questions and answers can be wrong.
"""
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from ragas import RunConfig
from ragas.testset import TestsetGenerator

from src.helper import download_hugging_face_embeddings, load_pdf_file

load_dotenv()

TESTSET_SIZE = 10

generator = TestsetGenerator.from_langchain(
    llm=ChatGroq(model_name="openai/gpt-oss-120b"),  # same model as app.py
    embedding_model=download_hugging_face_embeddings(),
)
testset = generator.generate_with_langchain_docs(
    load_pdf_file("data/"),
    testset_size=TESTSET_SIZE,
    run_config=RunConfig(max_workers=2, timeout=180),  # low concurrency for Groq rate limits
)

df = testset.to_pandas()
df.to_csv("testset.csv", index=False)
print(df[["user_input", "reference"]].to_string())
print(f"\nSaved {len(df)} questions to testset.csv")
