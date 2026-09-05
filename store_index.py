from dotenv import load_dotenv
import os
from src.helper import load_pdf_file, filter_to_minimal_docs, text_split, download_hugging_face_embeddings
from pinecone import Pinecone
from pinecone import ServerlessSpec 
from langchain_pinecone import PineconeVectorStore

load_dotenv()


PINECONE_API_KEY=os.environ.get('PINECONE_API_KEY')
GROQ_API_KEY=os.environ.get('GROQ_API_KEY')
# What it does: It securely loads your private API keys (passwords) from a hidden .env file into Python's memory. This prevents you from hardcoding sensitive passwords directly into your script.

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["GROQ_API_KEY"] = GROQ_API_KEY


extracted_data=load_pdf_file(data='data/')
filter_data = filter_to_minimal_docs(extracted_data)
text_chunks=text_split(filter_data) 
# What it does: It calls the helper functions you wrote earlier. It reads all the PDFs in the data/ folder, cleans up the messy metadata, and chops the large pages into small ~500-character chunks.

embeddings = download_hugging_face_embeddings()
# What it does: It downloads the all-MiniLM-L6-v2 model from Hugging Face. This is the mathematical tool that will convert your text chunks into 384-dimensional vectors.

pinecone_api_key = PINECONE_API_KEY
pc = Pinecone(api_key=pinecone_api_key)
# What it does: It uses your API key to log into your Pinecone cloud account and establishes a live connection.


index_name = "health-care-chatbot"  

if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

index = pc.Index(index_name)
# What it does: It checks your Pinecone account to see if a database called "health-care-chatbot" already exists.
# If it does not exist: It builds a brand new one.
    # It tells Pinecone to expect vectors that are exactly 384 numbers long (which perfectly matches the Hugging Face model you loaded).
    # It uses cosine similarity, which is the standard math formula for measuring how close two vectors are in space.
    # It hosts the database on AWS servers in the US East region.


docsearch = PineconeVectorStore.from_documents(
    documents=text_chunks,
    index_name=index_name,
    embedding=embeddings, 
)
# What it does: This is where the actual upload happens. It passes your list of text_chunks to LangChain, which automatically runs them through your embeddings model to turn them into vectors. Finally, it uploads both the text and the vectors into your "health-care-chatbot" Pinecone database.
