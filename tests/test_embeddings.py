"""Adaptateurs d'embedding fournis : contrat vérifié sans réseau ni clé."""

import json
from types import SimpleNamespace

import httpx
import pytest

from app.adapters.cohere_embedding import CohereEmbedding
from app.adapters.gemini_embedding import GeminiEmbedding
from app.domain.exceptions import ConfigurationError, EmbeddingError


def cohere_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_cohere_returns_one_vector_per_text_in_batches() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["texts"]
        calls.append(len(texts))
        assert request.headers["Authorization"] == "Bearer test-key"
        return httpx.Response(200, json={"embeddings": {"float": [[0.1, 0.2]] * len(texts)}})

    embedding = CohereEmbedding("test-key", client=cohere_client(handler))
    vectors = embedding.embed([f"passage {i}" for i in range(100)])

    assert len(vectors) == 100
    assert calls == [96, 4]
    assert embedding.model_name == "cohere/embed-multilingual-v3.0"


def test_cohere_error_is_explicit_and_hides_the_response() -> None:
    embedding = CohereEmbedding("test-key", client=cohere_client(lambda request: httpx.Response(401, text="secret")))
    with pytest.raises(EmbeddingError) as error:
        embedding.embed(["texte"])
    assert "secret" not in error.value.message


def test_missing_keys_are_configuration_errors() -> None:
    with pytest.raises(ConfigurationError):
        CohereEmbedding("")
    with pytest.raises(ConfigurationError):
        GeminiEmbedding(" ")


def test_gemini_returns_one_vector_per_text() -> None:
    def embed_content(model, contents, config):
        assert config.output_dimensionality == 768
        return SimpleNamespace(embeddings=[SimpleNamespace(values=(0.3, 0.4)) for _ in contents])

    client = SimpleNamespace(models=SimpleNamespace(embed_content=embed_content))
    embedding = GeminiEmbedding("test-key", client=client)

    assert embedding.embed(["a", "b"]) == [[0.3, 0.4], [0.3, 0.4]]
    assert embedding.model_name == "gemini/gemini-embedding-001-768d"
