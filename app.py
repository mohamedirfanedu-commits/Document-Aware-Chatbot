import os
import uuid
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from utils.doc_parser import parse_document
from utils.chunker import chunk_document
from utils.embedder import get_embeddings_model
from utils.indexer import FAISSIndexer, FAISS_INDEX_DIR
from utils.retriever import Retriever
from utils.rag_generator import generate_rag_answer, clear_session_history

# Load environment variables from .env file
load_dotenv()

# --- Configuration ---
UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "uploaded_docs")
ALLOWED_EXTENSIONS = {'pdf', 'docx', 'txt', 'pptx'}

# --- Flask App Setup ---
app = Flask(__name__, static_folder='static')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(FAISS_INDEX_DIR, exist_ok=True) # Ensure index directory exists

# Initialize core RAG components globally
try:
    embedder = get_embeddings_model()
    indexer = FAISSIndexer(embedder)
    retriever = Retriever(indexer)
    print("RAG components initialized successfully.")
except Exception as e:
    print(f"CRITICAL ERROR: Failed to initialize RAG components: {e}")
    # Consider exiting or adding a health check endpoint

# --- Utility Functions ---

def allowed_file(filename):
    """Checks if a file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# --- API Endpoints ---

@app.route('/')
def serve_frontend():
    """Serves the main chat UI."""
    return send_from_directory('static', 'index.html')

@app.route('/upload', methods=['POST'])
def upload_document():
    """
    POST /upload: Accepts a document, processes it (parse, chunk, embed), 
    creates a FAISS index, and returns a unique doc_id.
    """
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
        
    if file and allowed_file(file.filename):
        # 1. Save File
        original_filename = secure_filename(file.filename)
        # Use a UUID to prevent collisions, but keep original name in the ID
        doc_id = f"{uuid.uuid4().hex[:8]}_{original_filename}" 
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], doc_id)
        file.save(filepath)
        
        try:
            # 2. Parse, Chunk, Embed, and Index
            documents = parse_document(filepath)
            chunks = chunk_document(documents)
            
            # The FAISSIndexer handles embedding and storage
            indexer.create_index(doc_id, chunks)
            
            return jsonify({
                "doc_id": doc_id,
                "message": f"Document '{original_filename}' processed and indexed successfully.",
                "chunks_count": len(chunks)
            }), 201
            
        except Exception as e:
            # Cleanup on failure
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({"error": f"Document processing failed: {e}"}), 500
    
    return jsonify({"error": "File type not allowed"}), 400

@app.route('/ask', methods=['POST'])
def ask_question():
    """
    POST /ask: Receives a question and uses RAG to generate a contextual answer.
    Requires doc_id and session_id for context and history.
    """
    data = request.json
    doc_id = data.get('doc_id')
    question = data.get('question')
    session_id = data.get('session_id', str(uuid.uuid4())) # Generate a new session if none provided

    if not doc_id or not question:
        return jsonify({"error": "Missing 'doc_id' or 'question' in request."}), 400

    try:
        # 1. Retrieve relevant chunks
        retrieved_chunks = retriever.retrieve_chunks(doc_id, question, k=5)
        
        # 2. Generate RAG answer (handles history)
        answer, citations = generate_rag_answer(doc_id, session_id, question, retrieved_chunks)
        
        return jsonify({
            "answer": answer,
            "sources": citations,
            "doc_id": doc_id,
            "session_id": session_id
        }), 200
        
    except ValueError as e: # Catch errors from retriever/generator
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        print(f"Internal RAG error: {e}")
        return jsonify({"error": "An internal error occurred during answer generation."}), 500

@app.route('/docs', methods=['GET'])
def list_indexed_documents():
    """GET /docs: Lists all documents that have been indexed."""
    docs = indexer.list_indexed_docs()
    return jsonify({"indexed_documents": docs}), 200

@app.route('/doc/<doc_id>/meta', methods=['GET'])
def get_document_metadata(doc_id):
    """GET /doc/<id>/meta: Shows metadata for a specific indexed document."""
    meta = indexer.get_index_metadata(doc_id)
    if not meta:
        return jsonify({"error": f"Document ID '{doc_id}' not found."}), 404
    
    # Optionally add the original file path
    meta['original_filepath'] = os.path.join(app.config['UPLOAD_FOLDER'], doc_id)
    return jsonify(meta), 200

@app.route('/doc/<doc_id>', methods=['DELETE'])
def delete_document_index(doc_id):
    """DELETE /doc/<id>: Deletes the FAISS index and the uploaded file."""
    # 1. Delete FAISS Index
    index_deleted = indexer.delete_index(doc_id)
    
    # 2. Delete the uploaded file
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], doc_id)
    file_deleted = False
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
            file_deleted = True
        except OSError as e:
            print(f"Error deleting file {file_path}: {e}")

    # 3. Clear all chat history for this document
    clear_session_history(doc_id, session_id="*")

    if index_deleted or file_deleted:
        return jsonify({
            "message": f"Document '{doc_id}' successfully deleted.",
            "index_deleted": index_deleted,
            "file_deleted": file_deleted
        }), 200
    else:
        return jsonify({"error": f"Document ID '{doc_id}' not found or could not be deleted."}), 404

if __name__ == '__main__':
    # Flask runs on 127.0.0.1:5000 by default
    print("Starting Flask server...")
    app.run(debug=True, host='0.0.0.0', port=5000)