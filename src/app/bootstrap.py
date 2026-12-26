from dataclasses import dataclass
from pathlib import Path

from app.adapters.adk_text_generator import AdkTextGenerator
from app.adapters.chroma_vector_store import ChromaVectorStore
from app.adapters.deterministic_embedding import DeterministicEmbedding
from app.adapters.in_memory_vector_store import InMemoryVectorStore
from app.adapters.markdown_corpus import load_markdown_documents
from app.application.ports.embedding import EmbeddingPort
from app.application.ports.text_generator import TextGeneratorPort
from app.application.ports.vector_store import VectorStorePort
from app.application.use_cases.ask_with_rag import AskWithRag
from app.application.use_cases.chat_with_simulation import ChatWithSimulation
from app.application.use_cases.ingest_documents import IngestDocuments
from app.config import AppConfig
from app.domain.exceptions import ConfigurationError
from app.domain.retrieval import Document

FALLBACK_CORPUS = Path("tp/fixtures/music-library/corpus")


def build_vector_store(kind: str | None = None) -> VectorStorePort:
    kind = kind or AppConfig.VECTOR_STORE            # lu dans le .env
    if kind == "memory":
        return InMemoryVectorStore()
    if kind == "chroma":
        return ChromaVectorStore(str(AppConfig.CHROMA_DIR))
    raise ConfigurationError(f"APP_VECTOR_STORE inconnu : {kind!r}")


def load_corpus() -> tuple[Path, list[Document]]:
    for directory in (AppConfig.SOURCES_DIR, FALLBACK_CORPUS):
        documents = load_markdown_documents(directory) if directory.is_dir() else []
        if documents:
            return directory, documents
    raise ConfigurationError("Aucun document dans data/sources/ ni dans le corpus de secours.")


def build_embedding() -> EmbeddingPort:
    return DeterministicEmbedding()                 # même modèle partout


def create_ingestion() -> IngestDocuments:
    return IngestDocuments(build_embedding(), build_vector_store())


def build_text_generator() -> TextGeneratorPort:
    return AdkTextGenerator(keep_history=False)


@dataclass
class RagContainer:
    ingest_documents: IngestDocuments
    ask_with_rag: AskWithRag


def create_rag() -> RagContainer:
    embedding = build_embedding()                   # même modèle partout
    store = build_vector_store()                    # un seul index pour les deux
    return RagContainer(
        ingest_documents=IngestDocuments(embedding, store),
        ask_with_rag=AskWithRag(embedding, store, build_text_generator()),
    )


@dataclass
class ApplicationContainer:
    chat_with_simulation: ChatWithSimulation


def create_application() -> ApplicationContainer:
    text_generator = AdkTextGenerator(keep_history=True)
    return ApplicationContainer(
        chat_with_simulation=ChatWithSimulation(text_generator)
    )