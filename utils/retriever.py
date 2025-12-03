from typing import List
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from utils.indexer import FAISSIndexer
from utils.embedder import get_embeddings_model

class Retriever:
    """
    Handles retrieving relevant documents (chunks) from a specific FAISS index.
    """
    def __init__(self, indexer: FAISSIndexer):
        self.indexer = indexer

    def retrieve_chunks(self, doc_id: str, query: str, k: int = 4) -> List[Document]:
        """
        Retrieves the top-k most relevant chunks for a given query from a specific document's index.
        """
        try:
            # 1. Load the specific FAISS index
            vectorstore = self.indexer.load_index(doc_id)
            
            # 2. Perform similarity search
            # We use the vectorstore's as_retriever method to simplify the interface
            # The search logic is built into the vectorstore.
            retriever = vectorstore.as_retriever(search_kwargs={"k": k})
            
            # Retrieve documents
            retrieved_docs = retriever.invoke(query)
            
            return retrieved_docs
        
        except FileNotFoundError:
            raise ValueError(f"Document ID '{doc_id}' not found or indexed.")
        except Exception as e:
            print(f"Error during retrieval: {e}")
            return []

if __name__ == '__main__':
    # This module depends on a fully working indexer/embedder setup (see indexer.py example)
    # print("Retriever utility needs an index to be created first for testing.")
    pass