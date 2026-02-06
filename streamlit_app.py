#This code builds a Streamlit web app that lets users upload PDFs or images, extracts their text using PDF parsing and OCR, stores it in a vector database, and searches it using embeddings.
#When a question is asked, it retrieves relevant document chunks and uses an LLM (FLAN-T5) to generate an evidence-based answer from that content.

import streamlit as st
import uuid
from datetime import datetime
from typing import List, Dict, Any

import PyPDF2
from PIL import Image
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

import torch
from transformers import pipeline

import cv2
import numpy as np

try:
    import pytesseract
    OCR_AVAILABLE = True
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
except ImportError:
    OCR_AVAILABLE = False


st.set_page_config(
    page_title="RAG Document Q&A System - Improved OCR",
    page_icon="🤖",
    layout="wide",
)

def preprocess_image_for_ocr(pil_image: Image.Image) -> Image.Image:
    img = np.array(pil_image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )
    kernel = np.ones((2, 2), np.uint8)
    dilated = cv2.dilate(thresh, kernel, iterations=1)
    return Image.fromarray(dilated)


class ManualUploadRAGSystem:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, length_function=len
        )
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L12-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True},
        )
        self.vector_store = None
        self.processed_documents = []

        device = 0 if torch.cuda.is_available() else -1
        self.generator = pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
            device=device,
            max_length=512,
            do_sample=False,
            temperature=0.0,
        )

    def extract_text_from_pdf(self, pdf_file, filename: str) -> List[Document]:
        documents = []
        try:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            for page_num, page in enumerate(pdf_reader.pages):
                text = page.extract_text()
                if text and text.strip():
                    doc = Document(
                        page_content=text,
                        metadata={
                            'source': filename,
                            'type': 'pdf_text',
                            'extraction_method': 'pypdf2',
                            'page_number': page_num + 1,
                            'timestamp': datetime.now().isoformat(),
                            'doc_id': str(uuid.uuid4()),
                        },
                    )
                    documents.extend(self.text_splitter.split_documents([doc]))
            return documents
        except Exception as e:
            st.error(f"Failed to process PDF {filename}: {e}")
            return []

    def extract_text_from_image(self, image_file, filename: str) -> List[Document]:
        if not OCR_AVAILABLE:
            st.error("OCR not available! Install Tesseract OCR to process images.")
            return []
        try:
            image = Image.open(image_file)
            st.image(image, caption=f"Original: {filename}", width=300)
            processed_image = preprocess_image_for_ocr(image)
            st.image(processed_image, caption=f"Preprocessed: {filename}", width=300)
            text = pytesseract.image_to_string(processed_image, config=r'--psm 3')
            if text.strip():
                doc = Document(
                    page_content=text,
                    metadata={
                        'source': filename,
                        'type': 'image_ocr',
                        'extraction_method': 'tesseract_ocr',
                        'timestamp': datetime.now().isoformat(),
                        'doc_id': str(uuid.uuid4()),
                    },
                )
                st.success(f"✅ Text extracted from {filename}")
                with st.expander(f"📝 Extracted text from {filename}"):
                    st.text(text[:500] + "..." if len(text) > 500 else text)
                return self.text_splitter.split_documents([doc])
            else:
                st.warning(f"No text found in {filename}")
                return []
        except Exception as e:
            st.error(f"OCR failed for {filename}: {e}")
            return []

    def process_uploaded_files(self, uploaded_files) -> bool:
        if not uploaded_files:
            return False
        all_docs = []
        processed_count = 0
        for f in uploaded_files:
            filename = f.name
            ext = filename.lower().split('.')[-1]
            st.write(f"🔄 Processing: **{filename}**")
            f.seek(0)
            docs = []
            if ext == 'pdf':
                docs = self.extract_text_from_pdf(f, filename)
            elif ext in ['png', 'jpg', 'jpeg', 'bmp', 'tiff']:
                docs = self.extract_text_from_image(f, filename)
            else:
                st.warning(f"⚠️ Unsupported file type: {filename}")
                continue
            if docs:
                all_docs.extend(docs)
                processed_count += 1
                st.success(f"✅ {filename}: {len(docs)} chunks extracted")
            else:
                st.error(f"❌ Failed to extract text from {filename}")
        if all_docs:
            st.write(f"🗃️ Creating vector database with {len(all_docs)} chunks...")
            self.processed_documents.extend(all_docs)
            try:
                self.vector_store = Chroma.from_documents(
                    documents=self.processed_documents,
                    embedding=self.embeddings,
                )
                st.success(f"🎉 Processed {processed_count} files with {len(all_docs)} chunks!")
                st.success("✅ Ready to answer questions!")
                return True
            except Exception as e:
                st.error(f"Failed to create vector store: {e}")
                return False
        st.error("❌ No documents processed successfully")
        return False

    def ask_question(self, question: str, k: int = 6) -> Dict[str, Any]:
        if not self.vector_store:
            return {"error": "No documents processed yet. Please upload and process files first."}
        try:
            retrieved_docs = self.vector_store.similarity_search(question, k=k)
            if not retrieved_docs:
                return {
                    "question": question,
                    "answer": "No relevant information found in the uploaded documents.",
                    "sources": [],
                    "num_sources": 0,
                }
            context = "\n\n".join([doc.page_content for doc in retrieved_docs])
            prompt = (
               "You are a medical research assistant providing evidence-based answers. "
    "Your responses must be grounded STRICTLY in the provided context.\n\n"
    
    "CORE PRINCIPLES:\n"
    "• Factual accuracy: Use only information explicitly stated in the context\n"
    "• Completeness: Provide comprehensive answers with all relevant details\n"
    "• Precision: Include specific numbers, percentages, metrics, and technical terms\n"
    "• Scientific rigor: Maintain exact terminology and methodological accuracy\n\n"
    
    "ANSWERING RULES:\n"
    "1. Extract all relevant information from the context\n"
    "2. Structure answer in 2-3 complete, detailed sentences\n"
    "3. Include specific metrics (e.g., 91.6% precision, 82 participants, p<0.05)\n"
    "4. Preserve scientific terminology exactly as written\n"
    "5. If context lacks information, state clearly: 'Insufficient information in context'\n"
    "6. Never add external knowledge or assumptions\n\n"
    
    f"DOCUMENT CONTEXT:\n{context}\n\n"
    f"QUESTION: {question}\n\n"
    "EVIDENCE-GROUNDED ANSWER:"
            )
            generated_answer = self.generator(prompt)[0]['generated_text']

            sources = []
            for i, doc in enumerate(retrieved_docs, 1):
                sources.append(
                    {
                        'source_number': i,
                        'filename': doc.metadata.get('source', 'Unknown'),
                        'page_number': doc.metadata.get('page_number', 'Unknown'),
                    }
                )
            return {
                'question': question,
                'answer': generated_answer.strip(),
                'sources': sources,
                'num_sources': len(sources),
            }
        except Exception as e:
            return {"error": f"Error processing question: {str(e)}"}

    def get_stats(self):
        processed_files = 0
        total_chunks = 0
        if getattr(self, 'processed_documents', None):
            try:
                processed_files = len(set([doc.metadata.get('source', 'Unknown') for doc in self.processed_documents]))
            except Exception:
                processed_files = 0
            try:
                total_chunks = len(self.processed_documents)
            except Exception:
                total_chunks = 0
        return {
            'total_chunks': total_chunks,
            'vector_store_ready': getattr(self, 'vector_store', None) is not None,
            'ocr_available': OCR_AVAILABLE,
            'processed_files': processed_files,
        }


@st.cache_resource
def initialize_rag_system():
    return ManualUploadRAGSystem()


def main():
    st.title("🤖 RAG Document Q&A System with Improved OCR")
    st.markdown("**Upload PDFs and Images, then ask questions! The answer is generated by a Large Language Model using your documents as context.**")
    if OCR_AVAILABLE:
        st.success("✅ OCR Available - Can process images!")
    else:
        st.warning("⚠️ OCR Not Available - Only PDFs supported. Install Tesseract for images.")

    rag_system = initialize_rag_system()

    with st.sidebar:
        st.header("📊 System Status")
        try:
            stats = rag_system.get_stats()
        except Exception as e:
            st.error(f"Get Stats error: {e}")
            stats = {'processed_files': 0, 'total_chunks': 0, 'vector_store_ready': False, 'ocr_available': OCR_AVAILABLE}
        st.metric("Processed Files", stats['processed_files'])
        st.metric("Total Chunks", stats['total_chunks'])
        if stats['vector_store_ready']:
            st.success("✅ Ready to answer questions!")
        else:
            st.info("📤 Upload files to get started")
        st.write("**Supported Files:**")
        st.write("📄 PDFs")
        st.write("🖼️ Images (if OCR available)")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.header("📁 Upload Documents")
        uploaded_files = st.file_uploader(
            "Choose PDF or image files",
            type=['pdf', 'png', 'jpg', 'jpeg', 'bmp', 'tiff'],
            accept_multiple_files=True,
        )
        if uploaded_files:
            st.write(f"📁 {len(uploaded_files)} file(s) selected")
            for f in uploaded_files:
                ftype = "PDF" if f.name.lower().endswith('.pdf') else "Image"
                st.write(f"- {ftype}: {f.name}")
        if st.button("🔄 Process Uploaded Files", disabled=not uploaded_files):
            if uploaded_files:
                with st.spinner("Processing..."):
                    success = rag_system.process_uploaded_files(uploaded_files)
                    if success:
                        st.balloons()

    with col2:
        st.header("💬 Ask a Question")
        question = st.text_area("Enter your question:", height=130)
        with st.expander("⚙️ Advanced Options"):
            k_val = st.slider("Number of source chunks to retrieve:", 1, 10, 6)
        if st.button("🔍 Get Answer", disabled=not question.strip()):
            if not rag_system.vector_store:
                st.error("Please upload and process documents first.")
            else:
                with st.spinner("Generating answer..."):
                    result = rag_system.ask_question(question, k=k_val)
                    if 'error' in result:
                        st.error(result['error'])
                    else:
                        st.subheader("📝 Answer")
                        st.write(result['answer'])
                        if result['sources']:
                            st.subheader("📚 Source Pages")
                            for src in result['sources']:
                                st.markdown(f"- **{src['filename']}**, Page {src['page_number']}")


if __name__ == "__main__":
    main()
