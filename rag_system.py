#This code creates a RAG system that loads documents, converts them into vectors using a vector database, and stores them for searching.
#It provides an interactive mode where you can process PDFs and ask questions to retrieve relevant information from the stored documents.


from typing import List, Dict, Any
from pathlib import Path

#from document_processor import DocumentProcessor
from vector_manager import VectorDBManager
from config import PDF_DIR, IMAGE_DIR, SIMILARITY_TOP_K
from utils import setup_logging, get_files_in_directory, save_results

logger = setup_logging()

class RAGSystem:
    def __init__(self):
        print("🤖 Initializing RAG System...")
        self.vector_manager = VectorDBManager()
        self.processed_files = set()
        self.vector_manager.load_existing_vector_store()
        print("✅ RAG System ready!")
    
    def process_documents_from_folders(self) -> bool:
        print("\n📁 Scanning for documents...")
        pdf_files = get_files_in_directory(PDF_DIR, ['pdf'])
        print(f"📄 Found {len(pdf_files)} PDF files")
        
        if not pdf_files:
            print("❌ No PDF files found! Add PDFs to 'data/pdfs/'")
            return False
        
        all_documents = []
        for pdf_file in pdf_files:
            if pdf_file.name not in self.processed_files:
                print(f"🔄 Processing: {pdf_file.name}")
                docs = self.document_processor.process_pdf_file(pdf_file)
                if docs:
                    all_documents.extend(docs)
                    self.processed_files.add(pdf_file.name)
                    print(f"✅ Processed {pdf_file.name}: {len(docs)} chunks")
        
        if all_documents:
            print(f"🗃️  Creating vector database...")
            if self.vector_manager.vector_store is None:
                success = self.vector_manager.create_vector_store(all_documents)
            else:
                success = self.vector_manager.add_documents(all_documents)
            
            if success:
                print(f"🎉 Successfully processed {len(all_documents)} chunks!")
                return True
        
        print("❌ No documents processed")
        return False
    
    def ask_question(self, question: str, k: int = SIMILARITY_TOP_K, save_result: bool = False) -> Dict[str, Any]:
        if not self.vector_manager.vector_store:
            return {"error": "No documents processed yet. Run process_documents_from_folders() first."}
        
        try:
            print(f"🔍 Searching...")
            retrieved_docs = self.vector_manager.similarity_search(question, k=k)
            
            if not retrieved_docs:
                return {
                    "question": question,
                    "answer": "No relevant information found.",
                    "sources": [],
                    "num_sources": 0
                }
            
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
            
            answer = f"Based on {len(sources)} sources:\n\n"
            answer += "📚 **Sources Referenced:**\n"
            for source in sources:
                answer += f"• **{source['filename']}** ({source['type']})\n"
            
            return {
                'question': question,
                'answer': answer,
                'sources': sources,
                'num_sources': len(sources)
            }
            
        except Exception as e:
            return {"error": f"Error: {str(e)}"}
    
    def interactive_mode(self):
        print("\n🤖 RAG SYSTEM - INTERACTIVE MODE")
        print("Commands: 'process', 'status', 'quit'")
        
        while True:
            user_input = input("\n💬 Your input: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            elif user_input.lower() == 'process':
                self.process_documents_from_folders()
            elif user_input:
                result = self.ask_question(user_input, save_result=True)
                if 'error' in result:
                    print(f"❌ {result['error']}")
                else:
                    print(f"\n📝 ANSWER:\n{result['answer']}")
                    for source in result['sources']:
                        print(f"\n📄 {source['source_number']}. {source['filename']}")
                        print(f"   Preview: {source['content_preview']}")
