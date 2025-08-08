import os
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from ingest import ingest_document_from_url  # Import the new function
import pinecone

# --- CONFIGURATION & ENVIRONMENT VARIABLES ---

# Load environment variables from a .env file
load_dotenv()

# The API token required for authentication, loaded from the .env file
EXPECTED_TOKEN = os.getenv("HACKRX_TOKEN")
# Google API key for Gemini and embeddings
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# --- FASTAPI APP DEFINITION ---
app = FastAPI(
    title="HackRx 6.0 Query-Retrieval System",
    description="API for querying documents using an LLM and a vector database."
)

# --- DEPENDENCIES & AUTHENTICATION ---

# CRITICAL FIX: Use APIKeyHeader instead of OAuth2PasswordBearer
# This tells Swagger UI to look for a key in the Authorization header.
api_key_header = APIKeyHeader(name="Authorization")


def get_token(token: str = Depends(api_key_header)):
    """
    Validates the bearer token provided in the Authorization header.
    The token will be passed as "Bearer <token_value>".
    """
    if token.startswith("Bearer "):
        token = token.split(" ")[1]

    if token != EXPECTED_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return token


# --- Pydantic Models for API Request and Response (as per hackathon spec) ---
class HackRxRequest(BaseModel):
    documents: str
    questions: list[str]


class HackRxResponse(BaseModel):
    answers: list[str]


# --- INITIALIZE SERVICES ON STARTUP ---
try:
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is not set.")

    # Initialize the Gemini LLM and embeddings models once on startup
    embeddings_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GOOGLE_API_KEY)
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0.1, google_api_key=GOOGLE_API_KEY)

except Exception as e:
    print(f"Error during global service initialization: {e}")
    raise e


# --- MAIN API ENDPOINT (CORRECTED) ---
@app.post("/api/v1/hackrx/run", response_model=HackRxResponse)
async def run_submission(request_data: HackRxRequest, token: str = Depends(get_token)):
    """
    Runs the LLM-Powered Intelligent Query-Retrieval System for a given document and list of questions.
    """
    print("Processing a new request...")
    print(f"Document URL: {request_data.documents}")
    print(f"Questions: {request_data.questions}")

    answers = []

    try:
        # Step 1: Ingest the document and get a Pinecone vector store
        # This will create and populate the vector store with the new document.
        vector_store = ingest_document_from_url(request_data.documents)

        # New and improved prompt template for better answer generation
        custom_prompt = """
        You are an expert assistant for answering questions based on the provided document. 
        Your task is to provide a concise and direct answer to the user's question, using ONLY the context provided.

        If the answer cannot be found in the context, explicitly state "The policy does not contain information on this topic." Do not use any external knowledge.

        CONTEXT:
        {context}

        QUESTION: {question}

        ANSWER:
        """

        PROMPT = PromptTemplate(
            template=custom_prompt,
            input_variables=["context", "question"]
        )

        # Step 2: Create a RetrievalQA chain using the newly ingested vector store
        qa_chain = RetrievalQA.from_chain_type(
            llm,
            retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
            return_source_documents=False,
            chain_type_kwargs={"prompt": PROMPT}
        )

        # Step 3: Iterate through each question and get an answer
        for question in request_data.questions:
            print(f"Answering question: '{question}'")
            result = qa_chain.invoke({"query": question})
            answers.append(result['result'])

    except Exception as e:
        print(f"Error processing request: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"An internal server error occurred: {str(e)}"
        )
    finally:
        # It's good practice to delete the temporary index after use,
        # but for simplicity in this prototype, we'll leave it for now.
        # This will be important for cost-effectiveness in a production environment.
        pass

    return HackRxResponse(answers=answers)
