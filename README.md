# 🔥 RAG Document-Aware Chatbot

This project implements a complete, production-style Retrieval-Augmented Generation (RAG) chatbot using LangChain, FAISS, and Flask. It allows users to upload various documents (PDF, DOCX, TXT, PPTX), index them, and ask multi-turn, contextual questions based *only* on the document content.

## 🚀 Key Technologies
* **Backend:** Python, Flask (REST API)
* **RAG Framework:** LangChain (Loaders, Text Splitter, RAG Pipeline)
* **Vector Store:** FAISS (For efficient similarity search)
* **Embeddings & LLM:** OpenAI or Local Model (e.g., Llama 3 via Ollama)

## 💻 Local Setup and Run Instructions

### 1. Project Initialization

1.  **Clone the Repository (if applicable) and Navigate to the Directory.**
2.  **Create a Virtual Environment** (Recommended):
    ```bash
    python -m venv venv
    ```
3.  **Activate the Virtual Environment**:
    * **Windows:** `.\venv\Scripts\activate`
    * **macOS/Linux:** `source venv/bin/activate`

### 2. Install Dependencies

Install all necessary Python packages:

```bash
pip install -r requirements.txt