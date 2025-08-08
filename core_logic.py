from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings


def extract_json(text):
    """
    Extracts a JSON object string from a larger text.
    It looks for the first '{' and the last '}' to capture the entire object.
    """
    # Find the start of the JSON object
    start_index = text.find('{')
    # Find the end of the JSON object
    end_index = text.rfind('}')

    if start_index != -1 and end_index != -1 and end_index > start_index:
        json_str = text[start_index : end_index + 1]
        return json_str
    return None

def process_document(file_path):
    """
    Loads a PDF, splits it into chunks, and creates a Chroma vector store.
    """
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    # Use a recursive character text splitter for better chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    docs = text_splitter.split_documents(documents)

    # Initialize the embedding model
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    db = Chroma.from_documents(docs, embeddings)

    return db