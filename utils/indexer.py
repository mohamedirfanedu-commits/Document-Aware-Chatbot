import os
import shutil
from typing import List, Tuple
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from utils.embedder import get_embeddings_model

# Constants from .env
FAISS_INDEX_DIR = os.getenv("FAISS_INDEX_DIR", "faiss_index_storage")

class FAISSIndexer:
    """
    Manages the FAISS vector store, handling index creation and persistence.
    Stores a mapping from document ID (file name) to the specific index path.
    """
    def __init__(self, embeddings: Embeddings):
        self.embeddings = embeddings
        self.base_dir = FAISS_INDEX_DIR
        os.makedirs(self.base_dir, exist_ok=True)
        # Store metadata about which file maps to which index directory
        self.index_map_file = os.path.join(self.base_dir, "index_map.txt")
        self.index_map = self._load_index_map()

    def _load_index_map(self) -> dict:
        """Loads the document ID to index path mapping."""
        index_map = {}
        if os.path.exists(self.index_map_file):
            with open(self.index_map_file, 'r') as f:
                for line in f:
                    doc_id, index_path = line.strip().split('::')
                    index_map[doc_id] = index_path
        return index_map

    def _save_index_map(self):
        """Saves the document ID to index path mapping."""
        with open(self.index_map_file, 'w') as f:
            for doc_id, index_path in self.index_map.items():
                f.write(f"{doc_id}::{index_path}\n")

    def create_index(self, doc_id: str, chunks: List[Document]) -> str:
        """
        Creates a new FAISS index from document chunks and saves it.
        Returns the path to the saved index directory.
        """
        if doc_id in self.index_map:
            raise ValueError(f"Document ID '{doc_id}' already indexed.")
            
        print(f"Creating and saving index for doc_id: {doc_id}...")
        
        # Create the VectorStore
        vectorstore = FAISS.from_documents(chunks, self.embeddings)
        
        # Define the unique directory for this document's index
        index_dir = os.path.join(self.base_dir, doc_id)
        os.makedirs(index_dir, exist_ok=True)
        
        # Save the index and the documents (for metadata/retrieval)
        vectorstore.save_local(index_dir)
        
        self.index_map[doc_id] = index_dir
        self._save_index_map()
        
        print(f"Index created and saved successfully to: {index_dir}")
        return index_dir

    def load_index(self, doc_id: str) -> FAISS:
        """Loads a FAISS index based on its document ID."""
        index_path = self.index_map.get(doc_id)
        if not index_path or not os.path.exists(index_path):
            raise FileNotFoundError(f"Index for Document ID '{doc_id}' not found.")
        
        print(f"Loading index from: {index_path}")
        return FAISS.load_local(index_path, self.embeddings, allow_dangerous_deserialization=True)
    
    def delete_index(self, doc_id: str) -> bool:
        """Deletes the FAISS index and its associated directory."""
        index_path = self.index_map.get(doc_id)
        if not index_path:
            return False
        
        if os.path.exists(index_path):
            try:
                shutil.rmtree(index_path)
                print(f"Deleted index directory: {index_path}")
            except OSError as e:
                print(f"Error deleting index directory {index_path}: {e}")
                return False

        # Remove from map and save
        del self.index_map[doc_id]
        self._save_index_map()
        return True

    def list_indexed_docs(self) -> List[str]:
        """Returns a list of all indexed document IDs."""
        return list(self.index_map.keys())

    def get_index_metadata(self, doc_id: str) -> dict:
        """
        Retrieves metadata about the indexed document.
        Note: The full document content is not stored in this map, only the index location.
        """
        index_path = self.index_map.get(doc_id)
        if not index_path:
            return {}
        
        # To get more detailed metadata (like number of chunks),
        # we'd need to load the vectorstore. For simplicity, we just return the path.
        return {
            "doc_id": doc_id,
            "index_path": index_path,
            "is_available": os.path.exists(index_path)
        }

if __name__ == '__main__':
    # Example usage: Requires utils/embedder.py to be configured
    # embedder = get_embeddings_model()
    # indexer = FAISSIndexer(embedder)
    # 
    # # 1. Create a dummy document and chunks
    # doc_id = "test_doc_1"
    # dummy_chunks = [
    #     Document(page_content="The first paragraph of the document.", metadata={"source_file": "test_file.txt", "chunk_id": "test_file.txt_chunk_1"}),
    #     Document(page_content="The second important detail is this.", metadata={"source_file": "test_file.txt", "chunk_id": "test_file.txt_chunk_2"})
    # ]
    # 
    # # 2. Index the document
    # try:
    #     indexer.create_index(doc_id, dummy_chunks)
    # except ValueError: # Already exists
    #     print(f"Index for {doc_id} already exists.")

    # # 3. Load the index and test retrieval
    # try:
    #     vectorstore = indexer.load_index(doc_id)
    #     retrieved_docs = vectorstore.similarity_search("first paragraph")
    #     print("\nRetrieved documents:")
    #     for doc in retrieved_docs:
    #         print(f"- Content: {doc.page_content[:50]}... | Source: {doc.metadata.get('chunk_id')}")
    # except FileNotFoundError:
    #     pass

    # # 4. List and delete
    # print(f"\nIndexed documents: {indexer.list_indexed_docs()}")
    # # indexer.delete_index(doc_id)
    # # print(f"After deletion: {indexer.list_indexed_docs()}")
    pass