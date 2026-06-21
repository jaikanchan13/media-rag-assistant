# Media RAG Assistant

A Streamlit-based AI assistant that lets users upload PDF/TXT documents and ask questions about them using RAG.

## Features
- Upload PDF and TXT files
- Ask questions through a ChatGPT-style interface
- Uses LangChain for document loading and chunking
- Uses HuggingFace embeddings
- Stores embeddings in FAISS
- Uses Groq/Llama for answer generation
- Supports general AI chatbot responses when the answer is not in the documents
- Maintains chat history during the session

## Tech Stack
- Python
- Streamlit
- LangChain
- Groq API
- Llama 3.3 70B
- HuggingFace Embeddings
- FAISS
- PyPDFLoader

## How It Works

1. User uploads documents.
2. Documents are split into chunks.
3. Chunks are converted into embeddings.
4. FAISS stores and searches the embeddings.
5. Relevant chunks are sent to Llama through Groq.
6. The assistant generates an answer.

## How to Run

```bash
pip install -r requirements.txt
python -m streamlit run streamlit_app.py