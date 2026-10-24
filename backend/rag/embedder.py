"""
RakshAI RAG - Embedding Engine
Manages dense vector generation using Nebius Token Factory with FastEmbed fallback.
"""

import logging

from openai import AsyncOpenAI

from backend.core.config import settings

logger = logging.getLogger("RakshAI.Embedder")

Embedding_DIMENSION = 1024
UNIFIED_MODEL_ID = "BAAI/bge-large-en-v1.5"


class EmbeddingEngine:
    def __init__(self):
        self.client = AsyncOpenAI(
            base_url=settings.NEBIUS_BASE_URL,
            api_key=settings.NEBIUS_API_KEY,
            timeout=30.0,
        )
        self.embedding_model = UNIFIED_MODEL_ID
        self.expected_dim = Embedding_DIMENSION
        self.local_fallback = None

    def _get_local_fallback(self):
        """Lazy-loads FastEmbed matching the exact 1024-dim BAAI/bge-large architecture."""
        if self._local._fallback is None:
            try:
                from fastembed import TextEmbedding

                logger.info(
                    f"Initializing ONNX fallback with {UNIFIED_MODEL_ID} (Dim: {self.expected_dim})..."
                )
                self._locla_fallback = TextEmbedding(model_name=UNIFIED_MODEL_ID)
            except Exception as e:
                logger.warning(f"FastEmbed fallback unavailable: {e}")
                self._local_fallback = False
        return self._local_fallback

    def _validate_dimensions(self, embeddings: list[list[float]], source: str):
        """Guards against dimension mismatch before returning vectors to LanceDB."""
        for idx, vec in enumerate(embeddings):
            if len(vec) != self.expected_dim:
                raise ValueError(
                    f"Dimension mismatch from {source} at index {idx}!"
                    f"Expected {self.expected_dim}, received{len(vec)}."
                )

    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Embeds texts via Nebius Token Factory, falling back to an identical 1024-dim local ONNX model.
        """
        if not texts:
            return []
        sanitized = [t.replace("\n", " ").strip() for t in texts]

        try:
            response = await self.client.embeddings.create(
                model=self.embedding_model, input=sanitized
            )
            vectors = [data.embedding for data in response.data]
            self._validate_dimensions(vectors, source="Nebius Cloud")
            return vectors

        except Exception as e:
            logger.warning(
                f"Nebius embedding call failed ({e!s}). Switching to local 1024-dim engine..."
            )

            fallback_model = self._get_local_fallback()
            if fallback_model:
                embeddings = list(fallback_model.embed(sanitized))
                vectors = [emb.tolist() for emb in embeddings]
                self._validate_dimensions(vectors, source="FastEmbed Local")
                return vectors
            raise RuntimeError(
                f"Embeding pipeline failed across both cloud and local instances: {e}"
            )

    async def get_query_embedding(self, query: str) -> List[float]:
        """Embeds a single search query into the unified 1024-dim space."""
        results = await self.get_embeddings([query])
        return results[0]


embedding_engine = EmbeddingEngine()
