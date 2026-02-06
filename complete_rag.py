#This code reads PDF files, splits their text into smaller chunks, converts them into vectors using an AI model, and stores them in a vector database.
#Then, it lets you ask questions and retrieves the most relevant parts from those PDFs as answers.

import os
import io
import uuid
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime

import PyPDF2
from PIL import Image
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma, FAISS

class CompleteRAGSystem:
    def __init__(self):
        print("🤖 Initializing RAG System...")
        
        # Create directories
        self.base_dir = Path(".")
        self.data_dir = self.base_dir / "data"
        self.pdf_dir = self.data_dir / "pdfs"
        self.database_dir = self.base_dir / "database"
        
        for directory in [self.data_dir, self.pdf_dir, self.database_dir]:
            directory.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, length_function=len
        )
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        self.vector_store = None
        self.processed_files = set()
        print("✅ RAG System ready!")
    
    def get_pdf_files(self) -> List[Path]:
        """Get all PDF files from the pdfs directory"""
        pdf_files = []
        for ext in ['pdf', 'PDF']:
            pdf_files.extend(self.pdf_dir.glob(f"*.{ext}"))
        return sorted(pdf_files)
    
    def extract_text_from_pdf(self, pdf_path: Path) -> List[Document]:
        """Extract text from PDF file"""
        documents = []
        
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                full_text = ""
                
                for page_num, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    if text.strip():
                        full_text += f"\n\nPage {page_num + 1}:\n{text}"
                
                if full_text.strip():
                    doc = Document(
                        page_content=full_text,
                        metadata={
                            'source': pdf_path.name,
                            'type': 'pdf_text',
                            'extraction_method': 'pypdf2',
                            'timestamp': datetime.now().isoformat(),
                            'doc_id': str(uuid.uuid4())
                        }
                    )
                    documents.append(doc)
                    return self.text_splitter.split_documents(documents)
                
        except Exception as e:
            print(f"❌ Failed to process {pdf_path.name}: {e}")
        
        return []
    
    def process_documents(self) -> bool:
        """Process all PDF documents"""
        print("\n📁 Scanning for documents...")
        pdf_files = self.get_pdf_files()
        print(f"📄 Found {len(pdf_files)} PDF files")
        
        if not pdf_files:
            print("❌ No PDF files found! Add PDFs to 'data/pdfs/' folder")
            return False
        
        all_documents = []
        
        for pdf_file in pdf_files:
            if pdf_file.name not in self.processed_files:
                print(f"🔄 Processing: {pdf_file.name}")
                docs = self.extract_text_from_pdf(pdf_file)
                if docs:
                    all_documents.extend(docs)
                    self.processed_files.add(pdf_file.name)
                    print(f"✅ Processed {pdf_file.name}: {len(docs)} chunks")
                else:
                    print(f"⚠️  No text extracted from {pdf_file.name}")
        
        if all_documents:
            print(f"🗃️  Creating vector database with {len(all_documents)} chunks...")
            
            # Add unique IDs to documents
            for doc in all_documents:
                if 'doc_id' not in doc.metadata:
                    doc.metadata['doc_id'] = str(uuid.uuid4())
            
            # Create vector store
            self.vector_store = Chroma.from_documents(
                documents=all_documents,
                embedding=self.embeddings,
                persist_directory=str(self.database_dir / "chroma_db")
            )
            
            print(f"🎉 Successfully processed {len(all_documents)} document chunks!")
            print("✅ Ready to answer questions!")
            return True
        
        print("❌ No documents processed successfully")
        return False
    
    def ask_question(self, question: str, k: int = 4) -> Dict[str, Any]:
        """Ask a question and get answer with sources"""
        if not self.vector_store:
            return {"error": "No documents processed yet. Run process_documents() first."}
        
        try:
            print(f"🔍 Searching for relevant information...")
            
            # Retrieve relevant documents
            retrieved_docs = self.vector_store.similarity_search(question, k=k)
            
            if not retrieved_docs:
                return {
                    "question": question,
                    "answer": "No relevant information found in the processed documents.",
                    "sources": [],
                    "num_sources": 0
                }
            
            print(f"📚 Found {len(retrieved_docs)} relevant sources")
            
            # Prepare sources
            sources = []
            for i, doc in enumerate(retrieved_docs, 1):
                sources.append({
                    'source_number': i,
                    'filename': doc.metadata.get('source', 'Unknown'),
                    'type': doc.metadata.get('type', 'Unknown'),
                    'extraction_method': doc.metadata.get('extraction_method', 'Unknown'),
                    'content_preview': (doc.page_content[:200] + "..." 
                                      if len(doc.page_content) > 200 
                                      else doc.page_content).replace('\n', ' ')
                })
            
            # Generate answer
            answer = f"Based on {len(sources)} retrieved sources:\n\n"
            answer += "Here's the relevant information I found:\n\n"
            
            for i, doc in enumerate(retrieved_docs[:2], 1):  # Show top 2 results
                content = doc.page_content[:300].replace('\n', ' ')
                answer += f"**Source {i}:** {content}...\n\n"
            
            answer += "📚 **All Sources Referenced:**\n"
            for source in sources:
                answer += f"• **{source['filename']}** ({source['type']}, {source['extraction_method']})\n"
            
            answer += f"\n✅ **Found {len(sources)} relevant sources** - Full source traceability maintained!"
            
            return {
                'question': question,
                'answer': answer,
                'sources': sources,
                'num_sources': len(sources)
            }
            
        except Exception as e:
            return {"error": f"Error processing question: {str(e)}"}
    
    def interactive_mode(self):
        """Run interactive question-answering mode"""
        print("\n" + "="*60)
        print("🤖 RAG SYSTEM - INTERACTIVE MODE")
        print("="*60)
        print("Commands:")
        print("  'process' - Process documents from folders")
        print("  'quit'    - Exit")
        print("  Or just type your question!")
        print("-"*60)
        
        while True:
            user_input = input("\n💬 Your input: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            elif user_input.lower() in ['process', 'p']:
                self.process_documents()
            
            elif user_input:
                print(f"\n🤔 Processing question: '{user_input}'")
                result = self.ask_question(user_input)
                
                if 'error' in result:
                    print(f"❌ Error: {result['error']}")
                    continue
                
                print("\n" + "="*50)
                print("📝 ANSWER:")
                print("="*50)
                print(result['answer'])
                
                if result['sources']:
                    print("\n" + "="*50)
                    print("📚 DETAILED SOURCES:")
                    print("="*50)
                    
                    for source in result['sources']:
                        print(f"\n📄 {source['source_number']}. {source['filename']}")
                        print(f"   Type: {source['type']}")
                        print(f"   Method: {source['extraction_method']}")
                        print(f"   Preview: {source['content_preview']}")
                        print("-" * 45)
            
            else:
                print("Please enter a valid command or question.")

def main():
    print("🚀 RAG System Starting...")
    
    # Initialize RAG system
    rag_system = CompleteRAGSystem()
    
    # Check for PDF files
    pdf_count = len(list(Path("data/pdfs").glob("*.pdf")))
    print(f"\n📁 Found {pdf_count} PDF files in data/pdfs/")
    
    if pdf_count == 0:
        print("⚠️  No PDFs found! Please add PDF files to 'data/pdfs/' folder")
        print("Then run this script again.")
        return
    
    # Run interactive mode
    rag_system.interactive_mode()

if __name__ == "__main__":
    main()
