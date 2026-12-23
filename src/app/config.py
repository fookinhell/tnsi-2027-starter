"""Configuration centralisée de l'application."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Charge les variables depuis un éventuel .env local
load_dotenv()

# Seuil d'abstention de départ par modèle d'embedding (score cosinus), à calibrer sur votre corpus.
DEFAULT_MIN_SCORES = {"cohere": "0.35", "gemini": "0.65", "fake": "0.15"}


class AppConfig:
    """Paramètres applicatifs résolus au démarrage."""

    DATA_DIR: Path = Path(os.environ.get("APP_DATA_DIR", "./data")).resolve()
    SQLITE_DB_NAME: str = "app.sqlite3"
    LLM_PROVIDER: str = os.environ.get("APP_LLM_PROVIDER", "fake").strip().lower()
    COHERE_API_KEY: str = os.environ.get("COHERE_API_KEY", "")
    COHERE_MODEL: str = os.environ.get("COHERE_MODEL", "command-a-03-2025")
    GOOGLE_API_KEY: str = os.environ.get("GOOGLE_API_KEY", "")
    GEMINI_MODEL: str = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    OLLAMA_BASE_URL: str = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL: str = os.environ.get("OLLAMA_MODEL", "llama3")
    # TP S2 : modèle d'embedding du RAG. Chaque modèle a sa propre échelle de scores :
    # le seuil d'abstention part d'une valeur par modèle, à calibrer à l'étape 8 du RAG.
    EMBEDDING_PROVIDER: str = os.environ.get("APP_EMBEDDING_PROVIDER", "cohere").strip().lower()
    COHERE_EMBEDDING_MODEL: str = os.environ.get("COHERE_EMBEDDING_MODEL", "embed-multilingual-v3.0")
    GEMINI_EMBEDDING_MODEL: str = os.environ.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    RAG_MIN_SCORE: float = float(
        os.environ.get("APP_RAG_MIN_SCORE", DEFAULT_MIN_SCORES.get(EMBEDDING_PROVIDER, "0.15"))
    )
    VECTOR_STORE: str = os.environ.get("APP_VECTOR_STORE", "chroma").strip().lower()
    CHROMA_DIR: Path = Path(os.environ.get("APP_CHROMA_DIR", "./data/chroma"))
    GRAPH_STORE: str = os.environ.get("APP_GRAPH_STORE", "memory").strip().lower()
    # TP S3 : serveur MCP officiel de data.gouv (lecture seule, sans clé).
    # « local » lance le faux serveur fourni (tests, profil fake, réseau indisponible).
    DATAGOUV_MCP_URL: str = os.environ.get("APP_DATAGOUV_MCP_URL", "https://mcp.data.gouv.fr/mcp").strip()
    SOURCES_DIR: Path = Path(os.environ.get("APP_SOURCES_DIR", "./data/sources"))
    # Le prompt est un détail de la technologie LLM : il vit avec l'adaptateur qui le lit.
    ASSISTANT_INSTRUCTION_FILE: Path = Path(
        os.environ.get(
            "APP_ASSISTANT_INSTRUCTION",
            Path(__file__).resolve().parent / "adapters" / "prompts" / "assistant.md",
        )
    )

    @classmethod
    def get_db_path(cls) -> Path:
        """Retourne le chemin absolu vers la base SQLite (non utilisée en lot 0)."""
        return cls.DATA_DIR / cls.SQLITE_DB_NAME
