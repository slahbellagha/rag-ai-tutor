from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration, read from environment variables or backend/.env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM provider: "ollama" (local, free, offline) or "groq" (hosted, free tier, faster/better)
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    # Use an *instruct* model: thinking-only models (e.g. plain qwen3:4b) reason out loud and are slow
    ollama_model: str = "qwen3:4b-instruct"
    ollama_num_ctx: int = 4096  # context window; raise it on GPUs with more VRAM
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    # Embeddings always run locally through Ollama (multilingual, good for French)
    embed_model: str = "bge-m3"

    # Storage
    data_dir: Path = Path(__file__).resolve().parents[2] / "data"

    # Chunking and retrieval
    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 5
    candidates_per_retriever: int = 12


settings = Settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)
