import os
from dotenv import load_dotenv

load_dotenv()

PINECONE_API_KEY = os.getenv('PINECONE_API_KEY')
MONGODB_URI = os.getenv('MONGODB_URI')
MONGODB_DB_NAME = os.getenv('MONGODB_DB_NAME', 'KPS')

# LLM provider — set LLM_PROVIDER=gemini in .env to switch to Gemini
# Accepted values: "openai" (default) | "gemini"
LLM_PROVIDER   = os.getenv('LLM_PROVIDER', 'gemini').lower()   #or "openai"
OPENAI_MODEL   = os.getenv('OPENAI_MODEL',  'gpt-4o')
GEMINI_MODEL   = os.getenv('GEMINI_MODEL',  'gemini-3.1-flash-lite-preview')

INDEX_NAME = "ai-dashboard-nlq"
NAMESPACE = "__default__"

DDL_STORE_PATH = "ddl_store.json"
DOC_STORE_PATH = "doc_store.json"

DATA_FOLDER = "data_new/"
EMBEDDINGS_OUTPUT_DIR = "new_embeddings_output/"
PROCESSED_OUTPUT_PATH = "processed_output/"

DEFAULT_ALPHA = 0.8
DEFAULT_TOP_K = 5
BATCH_SIZE = 1

MEMORY_TURNS_WINDOW      = int(os.getenv("MEMORY_TURNS_WINDOW", "6"))
MEMORY_SUMMARY_THRESHOLD = int(os.getenv("MEMORY_SUMMARY_THRESHOLD", "12"))

# Auth / JWT
JWT_SECRET       = os.getenv("JWT_SECRET", "change-me-in-production")
JWT_ALGORITHM    = os.getenv("JWT_ALGORITHM", "HS256")
JWT_EXPIRY_HOURS = int(os.getenv("JWT_EXPIRY_HOURS", "24"))

# School → MongoDB database name mapping
# Add more schools here without touching any other file.
SCHOOL_DB_MAP: dict = {
    "KPS": os.getenv("KPS_DB_NAME", "KPS"),
    "KWS": os.getenv("KWS_DB_NAME", "KWS"),
}
