"""
RakshAI Cloud Core - Nebius Token Factory Async Gateway
Provides model-tier routing, live telemetry instrumentation, and resilience layers.
"""

import logging
import time
from typing import Any

from openai import APIError, APITimeoutError, AsyncOpenAI, RateLimitError
from pydantic import BaseModel

from backend.core.config import ModelTier, settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("RakshAI.NebiusGateway")


class UsageTelemetry(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_seconds: float = 0.0
    model_used: str = ""


class ModelResponse(BaseModel):
    content: str
    telemetry: UsageTelemetry
    finish_reason: str | None = None
    raw_response: dict[str, Any] | None = None


class NebiusGateway:
    """
    Centralized inference gateway routing tasks to Nebius Token Factory endpoints.
    """

    def __init__(self):
        self.client = AsyncOpenAI(
            base_url=settings.NEBIUS_BASE_URL,
            api_key=settings.NEBIUS_API_KEY,
            timeout=settings.DEFAULT_TIMEOUT_SECONDS,
            max_retries=settings.MAX_RETRIES,
        )
        self._tier_mapping = {
            ModelTier.REASONING: settings.MODEL_REASONING,
            ModelTier.CODER: settings.MODEL_CODER,
            ModelTier.FAST: settings.MODEL_FAST,
        }

    def resolve_model(self, tier_or_name: ModelTier | str) -> str:
        """Resolves a ModelTier enum or custom model string to the exact Nebius model ID."""
        if isinstance(tier_or_name, ModelTier):
            return self._tier_mapping.get(tier_or_name, settings.MODEL_REASONING)
        return tier_or_name

    async def generate(
        self,
        messages: list[dict[str, str]],
        tier: ModelTier | str = ModelTier.REASONING,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, str] | None = None,
    ) -> ModelResponse:
        """
        Executes an asynchronous chat completion with execution timing and token telemetry.
        """

        model_id = self.resolve_model(tier)
        temp = temperature if temperature is not None else settings.DEFAULT_TEMPERATURE
        tokens = max_tokens if max_tokens is not None else settings.MAX_OUTPUT_TOKENS

        start_time = time.perf_counter()

        try:
            logger.info(
                f"Dispatching inference to Nebius | Model: {model_id} | Tier: {tier}"
            )

            kwargs: dict[str, Any] = {
                "model": model_id,
                "messages": messages,
                "temperature": temp,
                "max_tokens": tokens,
            }
            if response_format:
                kwargs["response_format"] = response_format

            completion = await self.client.chat.completions.create(**kwargs)
            duration = round(time.perf_counter() - start_time, 3)
            choice = completion.choices[0]
            usage = completion.usage

            telemetry = UsageTelemetry(
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
                total_tokens=usage.total_tokens if usage else 0,
                latency_seconds=duration,
                model_used=model_id,
            )
            logger.info(
                f"Nebius call completed in {duration}s | Tokens: {telemetry.total_tokens} "
                f"({telemetry.prompt_tokens} in, {telemetry.completion_tokens} out)"
            )
            return ModelResponse(
                content=choice.message.content or "",
                telemetry=telemetry,
                finish_reason=choice.finish_reason,
            )
        except RateLimitError as e:
            logger.error(f"Nebius Rate Limit encountered: {e!s}")
            raise
        except APITimeoutError as e:
            logger.error(
                f"Nebius Request timed out after {settings.DEFAULT_TIMEOUT_SECONDS}s: {e!s}"
            )
            raise
        except APIError as e:
            logger.error(f"Nebius API error returned: {e!s}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error during Nebius inference: {e!s}")
            raise

    async def check_health(self) -> dict[str, Any]:
        """Validates that the Nebius API key is valid and lists available models."""
        try:
            models_response = await self.client.models.list()
            models_ids = [m.id for m in models_response.data]
            return {
                "status": "healthy",
                "available_models_count": len(models_ids),
                "sample_models": models_ids[:5],
            }
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}
