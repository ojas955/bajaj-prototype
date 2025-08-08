import os
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, UnstructuredURLLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
import pinecone
from pinecone import ServerlessSpec
from urllib.parse import urlparse
import requests
import io
from typing import List
from langchain.docstore.document import Document
import tempfile
import shutil

# --- CONFIGURATION ---
load_dotenv()
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
PINECONE_ENV = os.environ.get("PINECONE_ENVIRONMENT")
INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME")

def ingest_document_from_url(document_url: str) -> PineconeVectorStore:
    """
    Dynamically loads a document from a URL, splits it into chunks, creates embeddings,
    and uploads them to a Pinecone index. This function is called for each API request.

    Args:
        document_url: The URL of the document (e.g., a PDF blob).

    Returns:
        An initialized PineconeVectorStore instance populated with the new document.
    """
    temp_dir = None
    try:
        # --- 1. Load Document from URL and write to a temporary file ---
        print(f"Starting ingestion for document from URL: {document_url}")

        # Use requests to download the content
        response = requests.get(document_url)
        response.raise_for_status() # Raise an exception for bad status codes

        # Create a temporary directory and save the downloaded file
        temp_dir = tempfile.mkdtemp()
        temp_file_path = os.path.join(temp_dir, "temp_doc.pdf")
        with open(temp_file_path, "wb") as f:
            f.write(response.content)

        # --- 2. Load the temporary PDF and split into chunks ---
        loader = PyPDFLoader(temp_file_path)
        documents = loader.load()
        print(f"Loaded {len(documents)} pages from the URL.")

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        docs = text_splitter.split_documents(documents)
        print(f"Split document into {len(docs)} chunks.")

        # --- 3. Create Embeddings ---
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GOOGLE_API_KEY)

        # --- 4. Initialize Pinecone ---
        print("Initializing Pinecone...")
        pc = pinecone.Pinecone(api_key=PINECONE_API_KEY)

        if INDEX_NAME not in pc.list_indexes().names():
            raise ValueError(f"Pinecone index '{INDEX_NAME}' does not exist. Please create it first.")

        # --- 5. Upload to Pinecone ---
        print("Uploading document chunks to Pinecone...")
        vector_store = PineconeVectorStore(index_name=INDEX_NAME, embedding=embeddings)
        vector_store.add_documents(docs)
        print("✅ Ingestion complete!")

        return vector_store
    except Exception as e:
        print(f"Error loading document from URL: {e}")
        raise ValueError(f"Could not load document from {document_url}")
    finally:
        # --- 6. Clean up the temporary directory ---
        if temp_dir and os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
            print(f"Cleaned up temporary directory: {temp_dir}")
