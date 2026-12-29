import math

from threading import Lock

from app.schemas.knowledge import KnowledgeSearchResult


MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"


class RerankerUnavailableError(RuntimeError):
    pass


def load_cross_encoder(local_files_only: bool = True):

    from sentence_transformers import CrossEncoder
    from torch.nn import Identity

    return CrossEncoder(
        MODEL_ID,
        device="cpu",
        max_length=512,
        trust_remote_code=False,
        local_files_only=local_files_only,
        model_kwargs={"use_safetensors": True},
        activation_fn=Identity(),
    )


class CrossEncoderReranker:

    model_id = MODEL_ID

    def __init__(
        self,
        model_loader=None,
        batch_size: int = 8,
    ):

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        self._model_loader = (
            model_loader or load_cross_encoder
        )

        self._model = None
        self._lock = Lock()

        self.batch_size = batch_size

    def rerank(
        self,
        query: str,
        candidates: list[KnowledgeSearchResult],
        top_k: int,
    ) -> list[KnowledgeSearchResult]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not candidates:
            return []

        pairs = [
            (query, row.content)
            for row in candidates
        ]

        try:

            with self._lock:

                if self._model is None:

                    self._model = self._model_loader()

                predictions = self._model.predict(
                    pairs,
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                )

                scores = [
                    float(value)
                    for value in predictions
                ]

            if len(scores) != len(candidates):
                raise ValueError("Unexpected score count")

            if not all(
                math.isfinite(score)
                for score in scores
            ):
                raise ValueError("Non-finite model score")

        except Exception as exc:

            raise RerankerUnavailableError(
                "Cross-encoder unavailable"
            ) from exc

        ranked = [
            row.model_copy(
                update={"rerank_score": score}
            )
            for row, score in zip(
                candidates,
                scores,
                strict=True,
            )
        ]

        ranked.sort(
            key=lambda row: row.rerank_score,
            reverse=True,
        )

        return ranked[:top_k]