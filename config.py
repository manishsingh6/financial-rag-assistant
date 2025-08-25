
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    # OpenAI Settings
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

    # Application Settings
    APP_ENV = os.getenv("APP_ENV", "development")
    DEBUG = os.getenv("DEBUG", "True").lower() == "true"
    MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
    MAX_FILES_PER_SESSION = int(os.getenv("MAX_FILES_PER_SESSION", "20"))

    # Database Settings
    DATABASE_URL = os.getenv("DATABASE_URL")

    # Redis Settings
    REDIS_URL = os.getenv("REDIS_URL")

    # Vector Store Settings
    VECTOR_STORE_TYPE = os.getenv("VECTOR_STORE_TYPE", "faiss")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")

    # Security Settings
    SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-key")
    JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "jwt-secret-key")

    # Chart Generation Settings
    ENABLE_CHART_GENERATION = os.getenv("ENABLE_CHART_GENERATION", "True").lower() == "true"
    DEFAULT_CHART_TYPE = os.getenv("DEFAULT_CHART_TYPE", "bar")

    # File Upload Settings
    ALLOWED_EXTENSIONS = {
        "pdf", "xlsx", "xls", "csv", "docx", "doc", "txt"
    }

    # RAG Settings
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    RETRIEVAL_K = 5

    # Model Settings
    LLM_MODEL = "gpt-4o"
    LLM_TEMPERATURE = 0.1
    MAX_TOKENS = 1500

# Configuration instance
config = Config()
