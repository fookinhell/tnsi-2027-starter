"""Embedding Gemini (fourni, TP S2) : un vrai modèle sémantique, multilingue.

Passe par le SDK `google-genai`, déjà installé avec Google ADK.
https://ai.google.dev/gemini-api/docs/embeddings
"""

from google import genai
from google.genai import types

from app.domain.exceptions import ConfigurationError, EmbeddingError

BATCH_SIZE = 96
DIMENSIONS = 768  # le modèle accepte 768, 1536 ou 3072 dimensions


class GeminiEmbedding:
    """Implémente `EmbeddingPort` avec l'API d'embedding de Gemini."""

    def __init__(self, api_key: str, model: str = "gemini-embedding-001", client: genai.Client | None = None) -> None:
        if not api_key.strip():
            raise ConfigurationError("GOOGLE_API_KEY est obligatoire pour les embeddings Gemini.")
        self._model = model
        self._client = client or genai.Client(api_key=api_key, vertexai=False)

    @property
    def model_name(self) -> str:
        return f"gemini/{self._model}-{DIMENSIONS}d"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            vectors.extend(self._embed_batch(texts[start:start + BATCH_SIZE]))
        return vectors

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        try:
            result = self._client.models.embed_content(
                model=self._model,
                contents=texts,
                config=types.EmbedContentConfig(output_dimensionality=DIMENSIONS),
            )
            return [list(embedding.values) for embedding in result.embeddings]
        except Exception as error:
            # Les exceptions du SDK peuvent contenir la requête : message borné, aucun repli vers le fake.
            raise EmbeddingError(
                f"Échec de l'embedding Gemini ({type(error).__name__}). Vérifiez GOOGLE_API_KEY et le quota."
            ) from error
