#This code defines and creates all required project folders and sets configuration values for models, databases, and logging.
#It also stores important settings like embedding model, chunk size, and Tesseract OCR path for use across the project.

import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"
IMAGE_DIR = DATA_DIR / "images"
PROCESSED_DIR = DATA_DIR / "processed"
DATABASE_DIR = BASE_DIR / "database"
CHROMA_DIR = DATABASE_DIR / "chroma_db"
FAISS_DIR = DATABASE_DIR / "faiss_db"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
OUTPUT_DIR = BASE_DIR / "output"

# Create directories if they don't exist
for directory in [DATA_DIR, PDF_DIR, IMAGE_DIR, PROCESSED_DIR, 
                 DATABASE_DIR, CHROMA_DIR, FAISS_DIR, MODELS_DIR, LOGS_DIR, OUTPUT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Model configurations
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
SIMILARITY_TOP_K = 4

# Database settings
USE_CHROMA = True  # Set to False to use FAISS
PERSIST_DIRECTORY = str(CHROMA_DIR)

# Logging configuration
LOG_LEVEL = "INFO"
LOG_FILE = LOGS_DIR / "app.log"

# Tesseract path (Windows only - adjust path as needed)
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"  # Windows
# TESSERACT_PATH = "/usr/bin/tesseract"  # Linux/macOS
