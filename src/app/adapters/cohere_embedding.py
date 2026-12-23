"""Embedding Cohere (fourni, TP S2) : un vrai modèle sémantique, multilingue.

Un seul appel HTTP : on envoie des textes, l'API renvoie un vecteur par texte.
https://docs.cohere.com/reference/embed
"""

import httpx

from app.domain.exceptions import ConfigurationError, EmbeddingError

COHERE_EMBED_URL = "https://api.cohere.com/v2/embed"
BATCH_SIZE = 96  # limite de l'API : 96 textes par appel


class CohereEmbedding:
    """Implémente `EmbeddingPort` avec l'API d'embedding de Cohere."""

    def __init__(self, api_key: str, model: str = "embed-multilingual-v3.0",
                 client: httpx.Client | None = None) -> None:
        if not api_key.strip():
            raise ConfigurationError("COHERE_API_KEY est obligatoire pour les embeddings Cohere.")
        self._api_key = api_key
        self._model = model
        self._client = client or httpx.Client(timeout=30)

    @property
    def model_name(self) -> str:
        return f"cohere/{self._model}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            vectors.extend(self._embed_batch(texts[start:start + BATCH_SIZE]))
        return vectors

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        try:
            response = self._client.post(
                COHERE_EMBED_URL,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "model": self._model,
                    "texts": texts,
                    # Même type pour les passages et les questions : un seul modèle, une seule méthode.
                    "input_type": "search_document",
                    "embedding_types": ["float"],
                },
            )
            response.raise_for_status()
            return response.json()["embeddings"]["float"]
        except (httpx.HTTPError, KeyError, ValueError) as error:
            # Message borné : la réponse brute peut contenir la requête. Aucun repli vers le fake.
            raise EmbeddingError(
                f"Échec de l'embedding Cohere ({type(error).__name__}). Vérifiez COHERE_API_KEY et le quota."
            ) from error
