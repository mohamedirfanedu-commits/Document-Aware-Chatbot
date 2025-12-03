import os
from typing import List, Tuple, Dict
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatOllama

# --- THE FIX IS HERE ---
# In v1.0+, memory lives in 'langchain_classic'
try:
    from langchain_classic.memory import ConversationBufferWindowMemory
except ImportError:
    # Fallback if using an older version
    from langchain.memory import ConversationBufferWindowMemory

load_dotenv()

# --- Configuration Constants ---
# Try to get from .env, but use this default if it fails (prevents crash)
RAG_SYSTEM_PROMPT = os.getenv("RAG_SYSTEM_PROMPT", "You are a helpful AI assistant. Answer questions based only on the provided context.")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "llama3")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434")
LLM_PROVIDER = os.getenv("LLM_PROVIDER")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# In-memory store for chat history
CHAT_HISTORY_STORE: Dict[str, Dict[str, ConversationBufferWindowMemory]] = {}
MEMORY_WINDOW_SIZE = 5 

# --- LLM and Prompt Setup ---

def get_llm():
    if OPENAI_API_KEY:
        return ChatOpenAI(api_key=OPENAI_API_KEY, model="gpt-4o-mini", temperature=0.1)
    elif LLM_PROVIDER and LLM_PROVIDER.upper() == "OLLAMA":
        return ChatOllama(model=LLM_MODEL_NAME, base_url=LLM_BASE_URL, temperature=0.1)
    else:
        raise ValueError("No valid LLM configuration found.")

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="history"), 
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)

def format_context(docs: List[Document]) -> str:
    formatted_context = []
    for i, doc in enumerate(docs):
        citation = doc.metadata.get('chunk_id', 'Unknown Source')
        formatted_context.append(f"CONTEXT_{i+1} [Source: {citation}]:\n{doc.page_content}")
    return "\n---\n".join(formatted_context)

def get_memory(doc_id: str, session_id: str) -> ConversationBufferWindowMemory:
    if doc_id not in CHAT_HISTORY_STORE:
        CHAT_HISTORY_STORE[doc_id] = {}
        
    if session_id not in CHAT_HISTORY_STORE[doc_id]:
        CHAT_HISTORY_STORE[doc_id][session_id] = ConversationBufferWindowMemory(
            k=MEMORY_WINDOW_SIZE, 
            memory_key="history", 
            return_messages=True
        )
        
    return CHAT_HISTORY_STORE[doc_id][session_id]

def generate_rag_answer(doc_id: str, session_id: str, question: str, retrieved_chunks: List[Document]) -> Tuple[str, List[str]]:
    if not retrieved_chunks:
        return "I don't know. No relevant information was found in the document.", []
        
    try:
        llm = get_llm()
    except ValueError as e:
        return f"LLM Configuration Error: {e}", []

    memory = get_memory(doc_id, session_id)
    context_str = format_context(retrieved_chunks)
    
    chain = (
        RunnablePassthrough.assign(history=lambda x: memory.load_memory_variables({})['history'])
        | RAG_PROMPT
        | llm
    )
    
    inputs = {"question": question, "context": context_str}
    response = chain.invoke(inputs)
    answer = response.content
    
    memory.save_context({"input": question}, {"output": answer})
    
    citations = sorted(list(set(doc.metadata.get('chunk_id', 'Unknown Source') for doc in retrieved_chunks)))
    
    return answer, citations

def clear_session_history(doc_id: str, session_id: str):
    if doc_id in CHAT_HISTORY_STORE:
        if session_id == "*":
            del CHAT_HISTORY_STORE[doc_id]
        elif session_id in CHAT_HISTORY_STORE[doc_id]:
            del CHAT_HISTORY_STORE[doc_id][session_id]