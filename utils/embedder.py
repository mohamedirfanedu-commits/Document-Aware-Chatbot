import os
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import OllamaEmbeddings # For local models

load_dotenv()

def get_embeddings_model() -> Embeddings:
    """
    Initializes and returns the configured embeddings model.
    Prioritizes OpenAI if key is present, otherwise falls back to a local model via Ollama.
    """
    openai_key = os.getenv("OPENAI_API_KEY")
    llm_provider = os.getenv("LLM_PROVIDER") # Check if local model provider is set

    if openai_key:
        print("Using OpenAIEmbeddings.")
        return OpenAIEmbeddings(openai_api_key=openai_key, model="text-embedding-3-small")
    
    elif llm_provider and llm_provider.upper() == "OLLAMA":
        ollama_model = os.getenv("LLM_MODEL_NAME", "nomic-embed-text")
        ollama_base_url = os.getenv("LLM_BASE_URL", "http://localhost:11434")
        print(f"Using OllamaEmbeddings with model: {ollama_model}")
        try:
            return OllamaEmbeddings(
                model=ollama_model,
                base_url=ollama_base_url
            )
        except Exception as e:
            print(f"Ollama Embeddings initialization failed: {e}. Check if Ollama is running.")
            raise
    else:
        # Fallback to a placeholder or raise an error
        raise ValueError("No valid embedding model configuration found. Please set OPENAI_API_KEY or configure a local LLM (Ollama).")

if __name__ == '__main__':
    # Example usage
    try:
        embedder = get_embeddings_model()
        vector = embedder.embed_query("test query")
        print(f"Successfully generated embedding vector of size: {len(vector)}")
    except Exception as e:
        print(f"Embedding test failed: {e}")