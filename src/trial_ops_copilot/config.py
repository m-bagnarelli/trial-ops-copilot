"""Settings loaded from environment variables / .env (see .env.example)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["anthropic", "openai"] = "anthropic"
    llm_model: str = "claude-sonnet-5-5"
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("change-me-locally")

    # RAG: "local" runs BAAI/bge-small-en-v1.5 on the CPU; "hashing" is an offline smoke mode
    embeddings_provider: Literal["local", "hashing"] = "local"
    embeddings_model: str = "BAAI/bge-small-en-v1.5"
    embeddings_cache_dir: Path = Path("data/models")
    rag_index_dir: Path = Path("data/index")

    ctms_db_path: Path = Path("data/ctms/ctms.db")
    mcp_actions_url: str = "http://localhost:8001/mcp"  # where the agent finds the server
    mcp_host: str = "127.0.0.1"  # where the server listens (0.0.0.0 inside Docker)
    mcp_port: int = 8001
    copilot_mcp_port: int = 8002  # Stage 8: the copilot itself as an MCP server
    # Human in the loop: pause before every MCP (write) tool for approve / edit / reject
    require_action_approval: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
