#This code manages a vector database by converting documents into embeddings and storing them using Chroma
#It allows creating, loading, updating, and searching the vector store to retrieve documents similar to a user’s query.

import uuid
from typing import List, Optional
from pathlib import Path

from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma, FAISS

from config import EMBEDDING_MODEL, USE_CHROMA, PERSIST_DIRECTORY, FAISS_DIR, SIMILARITY_TOP_K
from utils import setup_logging

logger = setup_logging()

class VectorDBManager:
    def __init__(self, embedding_model_name: str = EMBEDDING_MODEL):
        logger.info(f"Initializing VectorDBManager with model: {embedding_model_name}")
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        self.vector_store = None
        self.document_metadata = {}
        
        logger.info("VectorDBManager initialized successfully")
    
    def create_vector_store(self, documents: List[Document], use_chroma: bool = USE_CHROMA) -> bool:
        """Create vector store from documents"""
        if not documents:
            logger.warning("No documents provided for vector store creation")
            return False
        
        logger.info(f"Creating vector store with {len(documents)} documents")
        
        # Add unique IDs to documents
        for doc in documents:
            if 'doc_id' not in doc.metadata:
                doc.metadata['doc_id'] = str(uuid.uuid4())
            self.document_metadata[doc.metadata['doc_id']] = doc.metadata
        
        try:
            if use_chroma:
                self.vector_store = Chroma.from_documents(
                    documents=documents,
                    embedding=self.embeddings,
                    persist_directory=PERSIST_DIRECTORY
                )
                logger.info(f"ChromaDB vector store created with {len(documents)} chunks")
            else:
                self.vector_store = FAISS.from_documents(
                    documents=documents,
                    embedding=self.embeddings
                )
                # Save FAISS index
                faiss_path = Path(FAISS_DIR) / "index"
                self.vector_store.save_local(str(faiss_path))
                logger.info(f"FAISS vector store created and saved with {len(documents)} chunks")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to create vector store: {e}")
            return False
    
    def load_existing_vector_store(self, use_chroma: bool = USE_CHROMA) -> bool:
        """Load existing vector store"""
        try:
            if use_chroma:
                if Path(PERSIST_DIRECTORY).exists():
                    self.vector_store = Chroma(
                        persist_directory=PERSIST_DIRECTORY,
                        embedding_function=self.embeddings
                    )
                    logger.info("Loaded existing ChromaDB vector store")
                    return True
            else:
                faiss_path = Path(FAISS_DIR) / "index"
                if faiss_path.exists():
                    self.vector_store = FAISS.load_local(
                        str(faiss_path),
                        embeddings=self.embeddings,
                        allow_dangerous_deserialization=True
                    )
                    logger.info("Loaded existing FAISS vector store")
                    return True
            
            logger.info("No existing vector store found")
            return False
            
        except Exception as e:
            logger.error(f"Failed to load existing vector store: {e}")
            return False
    
    def add_documents(self, documents: List[Document]) -> bool:
        """Add documents to existing vector store"""
        if not self.vector_store:
            logger.warning("No vector store initialized")
            return False
        
        try:
            for doc in documents:
                if 'doc_id' not in doc.metadata:
                    doc.metadata['doc_id'] = str(uuid.uuid4())
                self.document_metadata[doc.metadata['doc_id']] = doc.metadata
            
            self.vector_store.add_documents(documents)
            logger.info(f"Added {len(documents)} documents to existing vector store")
            return True
            
        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            return False
    
    def similarity_search(self, query: str, k: int = SIMILARITY_TOP_K) -> List[Document]:
        """Perform similarity search"""
        if not self.vector_store:
            logger.warning("Vector store not initialized")
            return []
        
        try:
            results = self.vector_store.similarity_search(query, k=k)
            logger.info(f"Found {len(results)} similar documents for query")
            return results
            
        except Exception as e:
            logger.error(f"Similarity search failed: {e}")
            return []
    
    def get_stats(self) -> dict:
        """Get vector store statistics"""
        return {
            'vector_store_initialized': self.vector_store is not None,
            'total_documents': len(self.document_metadata),
            'document_sources': list(set([
                meta.get('source', 'Unknown') 
                for meta in self.document_metadata.values()
            ]))
        }
