"""
RakshAI Cloud Core - Configuration & Model Registry
Defines environment variables, runtime timeouts, and Nebius model tiers.
"""

from enum import Enum

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelTier(str, Enum):
    """
    Model tiers mapped to specialized workloads:
    - REASONING: Deep industrial root-cause analysis, planning, LangGraph state decisions.
    - CODER: Sandboxed Python script generation, SCADA parsing, mathematical calculations.
    - FAST: Rapid categorization, metadata extraction, triage.
    """

    REASONING = "reasoning"
    CODER = "coder"
    FAST = "fast"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encodings="utf-8", extra="ignore"
    )

    # Project Info
    PROJECT_NAME: str = "RakshAI Industrial Workbench"
    VERSION: str = "1.0.0"
    ENVIRONMENT: str = Field(
        default="development", description="development | production | staging"
    )
    DEBUG: bool = False

    # Nebius Token Factory Configuration
    NEBIUS_API_KEY: str = Field(
        ..., description="Mandatory Nebius Token Factory API key"
    )
    NEBIUS_BASE_URL: str = Field(
        default="https://api.tokenfactory.nebius.com/v1/",
        description="OpenAI-compatible base URL for Nebius Token Factory",
    )

    # Model Registry (Nebius Model Identifiers)
    # Primary reasoning defaults to NVIDIA Nemotron or High-Parameter open-weight models
    MODEL_REASONING: str = Field(
        default="nvidia/Nemotron-3-Ultra-550b-a55b",
        description="High-tier reasoning model for ReAct orchestrator and HITL verification",
    )
    MODEL_CODER: str = Field(
        default="qwen/qwen2.5-coder-32b-instruct",
        description="Model optimized for Python code generation and data analysis",
    )
    MODEL_FAST: str = Field(
        default="nvidia/Nemotron-3_5-Lightning",
        description="High-throughput low-latency model for fast summaries and tool dispatch",
    )

    # Tavily Search API Configuration (Bonus Track Grounding)
    TAVILY_API_KEY: str | None = Field(
        default=None,
        description="API key for Tavily search to ground diagnoses in OSHA/ASME standards",
    )

    # Inference & Telemetry Limits
    DEFAULT_TIMEOUT_SECONDS: float = 45.0
    MAX_RETRIES: int = 3
    DEFAULT_TEMPERATURE: float = (
        0.2  # Low temperature for deterministic industrial diagnostics
    )
    MAX_OUTPUT_TOKENS: int = 2048

    # Vector DB / Persistence
    LANCEDB_URI: str = "./data/vector_store/rakshai_lancedb"


# Global singleton instance
settings = Settings()
