from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_chroma import Chroma

INDEX_PATH = "chroma_db"  # Chroma folder built by store_index.py
COLLECTION_NAME = "health-care-chatbot"

# Reuse YOUR existing helper functions (same ones store_index.py uses)
from src.helper import (
    load_pdf_file,
    filter_to_minimal_docs,
    text_split,
    download_hugging_face_embeddings,
)


# ----------------------------------------------------------------------
# Build the same chunks store_index.py built (needed for in-memory BM25).
# ----------------------------------------------------------------------
def _get_chunks(data_dir: str = "data/"): 
    extracted = load_pdf_file(data_dir)
    minimal = filter_to_minimal_docs(extracted)
    return text_split(minimal)
# This function takes a folder path, extracts the text from every page of every PDF, cleans the junk metadata, and finally returns a list of smaller Document chunks (max 500 chars) ready for the embedding model.
# 1.The shape of extracted: This is a list of full pages, loaded with messy metadata.
# [
#     # Page 1
#     Document(
#         page_content="Artificial Intelligence is a vast field of computer science...", # Full page of text
#         metadata={
#             "source": "data/AI_Guide.pdf",
#             "page": 0,
#             "author": "Tech Corp",
#             "creationDate": "2024-01-01"
#         }
    # )
# ]
# 2. The shape of minimal
# This is still a list of full pages, but the metadata is now clean.
# [
    # Page 1
    # Document(
        # page_content="Artificial Intelligence is a vast field of computer science...", # Still the full page of text
        # metadata={
            # "source": "data/AI_Guide.pdf" # Junk metadata is gone!
        # }
    # )
# ]

# What will be returned (The output of text_split)
# [
    # Chunk 1 (First ~500 characters of Page 1)
#     Document(
#         page_content="Artificial Intelligence is a vast field of computer science...", 
#         metadata={"source": "data/AI_Guide.pdf"}
#     ),
    
#     # Chunk 2 (Next ~500 characters, with a 20-character overlap)
#     Document(
#         page_content="ce... focusing on creating systems capable of performing tasks...", 
#         metadata={"source": "data/AI_Guide.pdf"}
#     )
# ]




# ----------------------------------------------------------------------
# Hybrid + re-ranked retriever.
# ----------------------------------------------------------------------
def build_hybrid_retriever(
    index_name: str,
    documents=None,
    data_dir: str = "data/",
    embeddings=None,
    k: int = 20,           
    top_n: int = 4,         
    dense_weight: float = 0.6,
    sparse_weight: float = 0.4,
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
):
    """
    Drop-in replacement for `docsearch.as_retriever(...)`.
    Returns a retriever you plug straight into your existing chain.
    """
    # Same HuggingFace embeddings you indexed with
    if embeddings is None:
        embeddings = download_hugging_face_embeddings()

    # --- Dense: local vector index saved by store_index.py ---
    # Chroma indexes the vectors with HNSW (approximate nearest-neighbour search), set to cosine in store_index.py.
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=index_name,
        create_collection_if_not_exists=False,  # fail loudly if store_index.py hasn't been run
    )
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": k}) 
    # This is the part that takes the user's query and finds chunks with a similar meaning using the 384-dimensional embeddings.

    # --- Sparse: BM25 in memory over the same chunks ---
    if documents is None:
        documents = _get_chunks(data_dir)
    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = k
    # This is the sparse search or keyword search. It ignores meaning and strictly looks for chunks that contain the exact vocabulary/keywords used in the query.

    # --- Combine (weighted Reciprocal Rank Fusion) ---
    ensemble = EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=[sparse_weight, dense_weight],
    )
# This is the hybrid search engine. The EnsembleRetriever runs both the vector search and the keyword search simultaneously. It then uses the Reciprocal Rank Fusion math algorithm to merge the two lists of chunks, ranking them based on how high they appeared in both searches.

    # --- Re-rank fused candidates with a cross-encoder ---
    cross_encoder = HuggingFaceCrossEncoder(model_name=reranker_model)
    reranker = CrossEncoderReranker(model=cross_encoder, top_n=top_n)
# This takes the fused list of candidate chunks from the ensemble step and runs them through a Cross-Encoder model. The model compares the query against every single chunk, gives each one a strict relevance score, and drops the ones with low scores (keeping only the top_n=4).

    return ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=ensemble,
    )
# This wraps everything together into one neat package. When you eventually pass a query to this retriever, it will automatically run the ensemble search, pass those results to the reranker, compress the output down to the top 4 chunks, and return that final context to be sent to your LLM.




# Here is exactly what happens step-by-step the moment a user types a question (like "What are the data trends for Q3?") and hits enter, using the retriever you just built.

# 1.The Dual Search Begins:
# BM25 and Pinecone work in parallel.
# The retriever takes the user's raw text query and immediately splits it down two different paths at the exact same time:
    # Path A (Keyword Search): The BM25 algorithm scans your documents for the exact words the user typed. It grabs its top 20 (k=20) matching chunks.
    # Path B (Semantic Search): The embedding model converts the user's text into a 384-dimensional vector. Pinecone searches its database for the 20 chunks that have the closest mathematical meaning to that vector.

# 2.Reciprocal Rank Fusion (RRF):
# Merging the two lists.
    # The EnsembleRetriever gathers the 20 chunks from BM25 and the 20 chunks from Pinecone. It merges them into a single master list. If a chunk appeared high up on both lists, it gets a massive score boost. It also applies your weights: it trusts the semantic search a little more (60% weight) than the keyword search (40% weight).

# 3.The Cross-Encoder Reads the Chunks:
# Scoring for true relevance.
    # Now you have a fused list of up to 40 candidate chunks, but some might be irrelevant. The CrossEncoderReranker steps in. It takes the user's original query and pairs it with Chunk 1, reads them together, and scores it. It does this for Chunk 2, Chunk 3, and so on. This model is very slow but incredibly accurate at understanding if a chunk actually answers the query.

# 4.Compression and Top-N Selection:
# Filtering out the noise.
    # Once every chunk has a new score from the Cross-Encoder, the retriever sorts the list from highest score to lowest. Because you set top_n=4, it aggressively chops off everything below the 4th chunk. The remaining chunks are thrown in the trash.

# 5.Delivery to the LLM
# The final output.
    # The retriever returns those final 4 highly-relevant, perfectly-ranked chunks back to your main Python script.

# At this point, this function's job is completely done. Your larger LangChain application takes over, pasting those 4 chunks into a prompt alongside the user's original question, and hands the whole package to an LLM (like Mistral or GPT-4) to write the final human-readable answer!