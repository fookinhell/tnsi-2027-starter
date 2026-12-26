from app.adapters.deterministic_embedding import DeterministicEmbedding
from app.adapters.in_memory_vector_store import InMemoryVectorStore
from app.application.use_cases.ingest_documents import IngestDocuments
from app.domain.retrieval import Document


def test_ingestion_is_idempotent() -> None:
    store = InMemoryVectorStore()
    ingest = IngestDocuments(DeterministicEmbedding(), store)
    doc = Document(id="guide", title="Guide", version="v1",
                   text="Premier paragraphe.\n\nDeuxième paragraphe.")

    assert ingest.execute([doc]) == 2   # deux paragraphes, deux passages
    ingest.execute([doc])              # on réindexe la même version
    assert store.size == 2             # … sans doublon
