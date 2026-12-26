from app.application.ports.embedding import EmbeddingPort
from app.application.ports.vector_store import VectorStorePort
from app.domain.retrieval import Chunk, Document


class IngestDocuments:
    def __init__(self, embedding: EmbeddingPort, vector_store: VectorStorePort,
                 max_chars: int = 800) -> None:
        self._embedding = embedding
        self._vector_store = vector_store
        self._max_chars = max_chars

    def execute(self, documents: list[Document]) -> int:           # étape 5
        chunks = [chunk for document in documents
                  for chunk in self._split(document)]
        embeddings = self._embedding.embed([chunk.text for chunk in chunks])
        self._vector_store.upsert(chunks, embeddings,
                                  self._embedding.model_name)
        return len(chunks)

    def _split(self, document: Document) -> list[Chunk]:             # étape 4
        paragraphs = [p.strip() for p in document.text.split("\n\n") if p.strip()]
        pieces = [p[i : i + self._max_chars]
                  for p in paragraphs for i in range(0, len(p), self._max_chars)]
        return [
            Chunk(id=f"{document.id}:{document.version}:{position}",
                  document_id=document.id, source_name=document.title,
                  text=text, position=position, version=document.version)
            for position, text in enumerate(pieces)
        ]
