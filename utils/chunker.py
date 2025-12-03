from typing import List
from langchain_core.documents import Document
# --- THE FIX IS HERE ---
from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_document(documents: List[Document], chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Document]:
    if not documents:
        return []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )

    chunks = text_splitter.split_documents(documents)

    for i, chunk in enumerate(chunks):
        source_id = chunk.metadata.get('source_file', 'unknown_doc')
        chunk.metadata['chunk_id'] = f"{source_id}_chunk_{i+1}"
        
    return chunks