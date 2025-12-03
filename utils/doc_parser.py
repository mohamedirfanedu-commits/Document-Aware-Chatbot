import os
from typing import List, Union
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader, UnstructuredPowerPointLoader
from langchain_core.documents import Document

def parse_document(file_path: str) -> List[Document]:
    """
    Parses a document (PDF, DOCX, TXT, PPTX) into a list of LangChain Documents.
    Each Document in the list represents a page or segment of the original file.
    """
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()

    loaders = {
        '.pdf': PyPDFLoader,
        '.docx': Docx2txtLoader,
        '.txt': TextLoader,
        '.pptx': UnstructuredPowerPointLoader,
    }

    loader_class = loaders.get(ext)
    
    if loader_class:
        # Loaders create Document objects. The Docx2txtLoader typically creates one Document.
        # PyPDFLoader creates one Document per page.
        loader = loader_class(file_path)
        try:
            documents = loader.load()
            # Add file path to metadata for better tracking
            for doc in documents:
                doc.metadata['source_file'] = os.path.basename(file_path)
            return documents
        except Exception as e:
            print(f"Error loading document {file_path}: {e}")
            raise RuntimeError(f"Could not load document: {e}")
    else:
        raise ValueError(f"Unsupported file type: {ext}")

if __name__ == '__main__':
    # Example usage (requires a test.pdf, test.docx, etc.)
    # doc = parse_document("test.pdf")
    # print(f"Loaded {len(doc)} documents/pages.")
    # print(doc[0].page_content[:100])
    pass