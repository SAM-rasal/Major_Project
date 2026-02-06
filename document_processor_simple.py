#This code reads text-based PDF files, extracts their content using PyPDF2, splits the text into smaller chunks, and stores them as structured documents with metadata.
#It logs and displays processing status and skips image files because OCR is not available.

import io
import uuid
from pathlib import Path
from typing import List
from datetime import datetime

import PyPDF2
from PIL import Image

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from config import CHUNK_SIZE, CHUNK_OVERLAP
from utils import setup_logging

logger = setup_logging()

class DocumentProcessor:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len
        )
        print("📄 Document Processor initialized (TEXT PDFs ONLY)")
    
    def process_pdf_file(self, pdf_path: Path) -> List[Document]:
        """Process a PDF file and return document chunks (TEXT ONLY)"""
        logger.info(f"Processing PDF: {pdf_path.name}")
        print(f"📄 Processing: {pdf_path.name}")
        
        try:
            with open(pdf_path, 'rb') as file:
                return self._extract_text_from_pdf_only(file, pdf_path.name)
        except Exception as e:
            logger.error(f"Failed to process PDF {pdf_path}: {e}")
            print(f"❌ Failed to process {pdf_path.name}: {e}")
            return []
    
    def process_image_file(self, image_path: Path) -> List[Document]:
        """Process an image file - OCR NOT AVAILABLE"""
        logger.warning(f"OCR disabled - cannot process image: {image_path.name}")
        print(f"⚠️  OCR not available - skipping image: {image_path.name}")
        return []
    
    def _extract_text_from_pdf_only(self, pdf_file, filename: str) -> List[Document]:
        """Extract text from PDF using PyPDF2 only"""
        documents = []
        
        try:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            full_text = ""
            
            for page_num, page in enumerate(pdf_reader.pages):
                text = page.extract_text()
                if text.strip():
                    full_text += f"\n\nPage {page_num + 1}:\n{text}"
            
            if full_text.strip():
                doc = Document(
                    page_content=full_text,
                    metadata={
                        'source': filename,
                        'type': 'pdf_text',
                        'extraction_method': 'pypdf2',
                        'timestamp': datetime.now().isoformat(),
                        'doc_id': str(uuid.uuid4())
                    }
                )
                documents.append(doc)
                logger.info(f"Successfully extracted text from {filename}")
                print(f"✅ Extracted text from {filename}")
                return self.text_splitter.split_documents(documents)
            else:
                logger.warning(f"No text found in {filename} - might be scanned PDF")
                print(f"⚠️  No readable text found in {filename} (might be scanned)")
                return []
                
        except Exception as e:
            logger.error(f"Text extraction failed for {filename}: {e}")
            print(f"❌ Text extraction failed for {filename}: {e}")
            return []
