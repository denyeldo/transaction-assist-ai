import math

from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings

from app.config.settings import Settings


class EmbeddingClient:

    def __init__(self, settings: Settings):

        self.settings = settings

        if settings.embedding_dimensions <= 0:
            raise ValueError("Embedding dimensions must be positive")

        if settings.embedding_batch_size <= 0:
            raise ValueError("Embedding batch size must be positive")

        self.embeddings = self.create_provider()

    def create_provider(self) -> Embeddings:

        match self.settings.embedding_provider:

            case "ollama":

                return OllamaEmbeddings(
                    model=self.settings.embedding_model,
                    base_url=self.settings.embedding_base_url,
                    client_kwargs={"timeout": self.settings.embedding_timeout},
                )

            case "openai":

                return OpenAIEmbeddings(
                    model=self.settings.embedding_model,
                    api_key=self.settings.embedding_api_key,
                    base_url=self.settings.embedding_base_url,
                    dimensions=self.settings.embedding_dimensions,
                    request_timeout=self.settings.embedding_timeout,
                    max_retries=0,
                )

            case _:

                raise ValueError("Unsupported embedding provider")

    def embed_query(
        self,
        text: str,
    ) -> list[float]:

        if not text.strip():
            raise ValueError("Query text cannot be empty")

        vector = self.embeddings.embed_query(text)

        self.validate_vector(vector)

        return vector

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Document text cannot be empty")

        all_vectors = []

        batch_size = self.settings.embedding_batch_size

        for start in range(0, len(texts), batch_size):

            batch = texts[start : start + batch_size]

            vectors = self.embeddings.embed_documents(batch)

            if len(vectors) != len(batch):
                raise ValueError("Embedding count mismatch")

            for vector in vectors:
                self.validate_vector(vector)

            all_vectors.extend(vectors)

        return all_vectors

    def validate_vector(
        self,
        vector: list[float],
    ) -> None:

        expected = self.settings.embedding_dimensions

        if len(vector) != expected:

            raise ValueError(
                f"Expected {expected} dimensions, " f"received {len(vector)}"
            )

        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Embedding contains invalid values")

        if not any(value != 0 for value in vector):
            raise ValueError("Embedding cannot be a zero vector")
