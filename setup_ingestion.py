import os
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
import pinecone
from pinecone import ServerlessSpec

def ingest_document():
    """
    Loads a PDF, splits it into chunks, creates embeddings,
    and uploads them to a Pinecone index. This is a one-time setup script.
    """
    # --- CONFIGURATION ---
    load_dotenv()
    google_api_key = os.environ.get("GOOGLE_API_KEY")
    pinecone_api_key = os.environ.get("PINECONE_API_KEY")
    pinecone_env = os.environ.get("PINECONE_ENVIRONMENT")
    index_name = os.environ.get("PINECONE_INDEX_NAME")
    document_path = "Arogya Sanjeevani Policy - CIN - U10200WB1906GOI001713 1.pdf"

    if not all([google_api_key, pinecone_api_key, pinecone_env, index_name]):
        print("Error: Missing one or more required environment variables.")
        return

    print(f"Starting ingestion for document: {document_path}")
    if not os.path.exists(document_path):
        print(f"Error: Document not found at path: {document_path}")
        return

    loader = PyPDFLoader(document_path)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages.")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs = text_splitter.split_documents(documents)
    print(f"Split document into {len(docs)} chunks.")

    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=google_api_key)

    print("Initializing Pinecone...")
    pc = pinecone.Pinecone(api_key=pinecone_api_key)

    if index_name not in pc.list_indexes().names():
        print(f"Index '{index_name}' not found. Creating a new one...")
        embedding_dim = len(embeddings.embed_query("test query"))

        try:
            env_parts = pinecone_env.rsplit('-', 1)
            if len(env_parts) != 2 or env_parts[1] not in ['gcp', 'aws', 'azure']:
                raise ValueError("Invalid format")
            region, cloud = env_parts
        except (ValueError, IndexError):
            print(f"Error: Invalid PINECONE_ENVIRONMENT format: '{pinecone_env}'.")
            return

        print(f"Creating index with cloud='{cloud}' and region='{region}'...")
        pc.create_index(
            name=index_name,
            dimension=embedding_dim,
            metric='cosine',
            spec=ServerlessSpec(cloud=cloud, region=region)
        )
        # Wait for the index to be ready
        print("Waiting for 10 seconds for the index to initialize...")
        time.sleep(10)
        print(f"Index '{index_name}' created successfully.")
    else:
        print(f"Index '{index_name}' already exists.")

    print("Uploading documents to Pinecone...")
    # Use an instance of the vector store to add documents
    vector_store = PineconeVectorStore(index_name=index_name, embedding=embeddings)
    vector_store.add_documents(docs)
    print("✅ Ingestion complete!")

if __name__ == "__main__":
    ingest_document()
