from dotenv import load_dotenv
import os
from src.helper import load_pdf_file, filter_to_minimal_docs, text_split, download_hugging_face_embeddings
import shutil
from langchain_chroma import Chroma
from src.retriever import INDEX_PATH, COLLECTION_NAME

load_dotenv()


extracted_data=load_pdf_file(data='data/')
filter_data = filter_to_minimal_docs(extracted_data)
text_chunks=text_split(filter_data) 
# What it does: It calls the helper functions you wrote earlier. It reads all the PDFs in the data/ folder, cleans up the messy metadata, and chops the large pages into small ~500-character chunks.

embeddings = download_hugging_face_embeddings()
# What it does: It downloads the all-MiniLM-L6-v2 model from Hugging Face. This is the mathematical tool that will convert your text chunks into 384-dimensional vectors.

shutil.rmtree(INDEX_PATH, ignore_errors=True)  # rebuild from scratch so re-running doesn't add duplicate chunks
docsearch = Chroma.from_documents(
    documents=text_chunks,
    embedding=embeddings,
    collection_name=COLLECTION_NAME,
    persist_directory=INDEX_PATH,
    collection_configuration={"hnsw": {"space": "cosine"}},  # Chroma's default distance is L2
)
print(f"Saved {docsearch._collection.count()} chunks to Chroma at {INDEX_PATH}/")
# What it does: Turns every chunk into a 384-number vector and stores text + vectors in a local Chroma database,
# which builds an HNSW index over the vectors for fast approximate nearest-neighbour search (no API key needed).
